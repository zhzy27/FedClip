"""Local CNN rank-band coefficients and additional CLIP gradients for tail fill."""
from contextlib import contextmanager
import math

import torch

from utils.multi_group_svd import DEFAULT_FACTORIZED_LAYERS, factorized_layers


MODES = ('none', 'band_reset', 'band_persistent', 'tail_clip')
BAND_MODES = MODES[1:3]
KEY = 'cnn_private_rank_bands'
LAYER_STATE = '_cnn_band_coefficients'


def add_arguments(parser):
    parser.add_argument('--multi_cnn_local_strategy', choices=MODES, default='none')
    parser.add_argument('--multi_cnn_band_lr_scale', type=float, default=1.)
    parser.add_argument('--multi_cnn_band_min', type=float, default=.5)
    parser.add_argument('--multi_cnn_band_max', type=float, default=1.5)
    parser.add_argument('--multi_cnn_tail_clip_beta', type=float, default=1.)


def mode(args):
    return getattr(args, 'multi_cnn_local_strategy', 'none')


def beta(args):
    return getattr(args, 'multi_cnn_tail_clip_beta', 1.)


def tail_clip_active(args):
    return mode(args) == 'tail_clip' and beta(args) > 0 and getattr(args, 'multi_clip_mse_lambda', 0) > 0


def validate(args):
    strategy = mode(args)
    if strategy not in MODES:
        raise ValueError(f'Invalid CNN local strategy: {strategy}')
    scale = getattr(args, 'multi_cnn_band_lr_scale', 1.)
    low, high = getattr(args, 'multi_cnn_band_min', .5), getattr(args, 'multi_cnn_band_max', 1.5)
    if not all(map(math.isfinite, (scale, low, high, beta(args)))) or not (
            scale > 0 and 0 < low <= 1 <= high and low < high and beta(args) >= 0):
        raise ValueError('Require positive band LR scale, finite positive bounds containing 1, and nonnegative tail CLIP beta')
    if strategy == 'none':
        return
    validate_scope(args)
    if (getattr(args, 'multi_proto_mode', 'none') != 'none' or getattr(args, 'multi_proto_lambda', 0)
            or getattr(args, 'multi_kd_mode', 'none') != 'none'
            or getattr(args, 'multi_cnn_tail_protect_lambda', 0)
            or getattr(args, 'multi_svd_spectral_mode', 'none') != 'none'
            or getattr(args, 'multi_fc1_tail_scale_strength', 0)
            or getattr(args, 'use_asymmetric_lr', 0) or getattr(args, 'use_loss_specific_u_scaling', 0)):
        raise ValueError('CNN local strategies do not combine with prototype, KD, tail protection, spectral or LR modifiers')
    cap = getattr(args, 'local_grad_clip', None)
    if cap is None or not math.isfinite(cap) or cap <= 0:
        raise ValueError('CNN local strategies require positive global gradient clipping')


def validate_scope(args):
    if (args.algorithm != 'FedMultiGroupProj' or args.model_family != 'Decom_CNN-5-512'
            or not getattr(args, 'multi_svd', False) or not getattr(args, 'multi_avg_proto_ablation', False)
            or args.num_server_models != 1 or args.join_ratio != 1. or args.multi_group_mode != 'group_avg_only'
            or getattr(args, 'multi_svd_aggregation', 'full_avg') != 'previous_tail_fill'
            or getattr(args, 'multi_fc1_local_mode', 'full') != 'full'
            or getattr(args, 'multi_cnn_schedule_layers', 'fc1') != 'fc1'
            or factorized_layers(args) != DEFAULT_FACTORIZED_LAYERS
            or getattr(args, 'multi_last_epoch_protocol', False)
            or getattr(args, 'multi_head_mode', 'shared') != 'shared'
            or getattr(args, 'target_head_mode', 'shared') != 'shared'
            or getattr(args, 'target_local_schedule', 'joint') != 'joint'):
        raise ValueError('Requires full-participation K1 CNN previous_tail_fill, shared head, full local mode and all three factorized layers')


def protocol(args):
    return dict(mode=mode(args), layers=list(DEFAULT_FACTORIZED_LAYERS),
                band_lr_scale=getattr(args, 'multi_cnn_band_lr_scale', 1.),
                band_bounds=[getattr(args, 'multi_cnn_band_min', .5), getattr(args, 'multi_cnn_band_max', 1.5)],
                tail_clip_beta=beta(args), tail_clip_active=tail_clip_active(args),
                forward='single full-rank forward; scale U once for private extra bands',
                band_retention='client and layer-specific download slot ranges; no cross-round vector identity assumed',
                frobenius_and_upload='original unscaled factors',
                clipping='one global norm over network and any private coefficients',
                extra_gradient='CLIP-only before clipping; multiplier 1 + beta * (1 - training sample coverage)',
                gradient_norm_sampling='first update of each local epoch, before clipping, combined U/V L2')


def coverage_rows(ranks, samples):
    """Group distinct actual ranks in ascending order, weighted by original train counts."""
    if not ranks or ranks.keys() != samples.keys() or any(n <= 0 for n in samples.values()):
        raise ValueError('Rank coverage requires all participants and positive training sample counts')
    total = sum(samples.values())
    left, rows = 0, []
    for right in sorted(set(ranks.values())):
        owners = [cid for cid, rank in ranks.items() if rank >= right]
        mass = sum(samples[cid] for cid in owners)
        rows.append(dict(start=left, end=right, contributor_count=len(owners),
                         contributor_train_samples=mass, total_train_samples=total, coverage=mass/total))
        left = right
    return rows


def prepare_round(server, download):
    args = server.args
    if mode(args) not in BAND_MODES and not tail_clip_active(args):
        return
    samples = {client.id: client.train_samples for client in server.selected_clients}
    bands = {name: coverage_rows(ranks, samples) for name, ranks in download.ranks.items()}
    server.cnn_band_coverage.extend(dict(loop_round=server.loop_round, completed_train_count=server.loop_round+1,
        layer=name, **b) for name, rows in bands.items() for b in rows)
    for client in server.clients:
        model = client.model_set[0]
        local = {name: [b for b in rows if b['end'] <= model.get_submodule(name).rank]
                 for name, rows in bands.items()}
        if mode(args) in BAND_MODES:
            previous = getattr(client, 'cnn_band_state', None)
            client.cnn_band_state = BandState(client, model, local, previous)
        else:
            client.cnn_tail_clip_state = TailClip(model, local, beta(args))


def factor_parameters(name, layer):
    return (layer.conv_u, layer.conv_v) if name == 'conv2' else (layer.weight_u, layer.weight_v)


def attach_band_values(layer, bounds, values):
    if (len(bounds) != values.numel()+1 or not bounds or bounds[-1] != layer.rank
            or any(a >= b for a, b in zip([0]+list(bounds[:-1]), bounds))):
        raise ValueError('Private coefficient slots do not match the actual layer rank')
    if values.numel():
        # Deliberately not a Parameter or buffer. Recovery sees only the original factors.
        setattr(layer, LAYER_STATE, (tuple(b-a for a, b in zip([0]+list(bounds[:-1]), bounds)), values))


class BandState:
    def __init__(self, client, model, bands, previous):
        self.client_id, self.loop = client.id, client.download_round
        self.strategy = mode(client.args)
        self.low = getattr(client.args, 'multi_cnn_band_min', .5)
        self.high = getattr(client.args, 'multi_cnn_band_max', 1.5)
        self.lr = client.learning_rate * getattr(client.args, 'multi_cnn_band_lr_scale', 1.)
        self.band_slots = bands
        self.layers = {name: model.get_submodule(name) for name in DEFAULT_FACTORIZED_LAYERS}
        self.layout = {name: dict(bounds=[b['end'] for b in bands[name]], max_rank=layer.max_rank,
                                  factor_shapes=[list(p.shape) for p in factor_parameters(name, layer)])
                       for name, layer in self.layers.items()}
        inherit = self.strategy == 'band_persistent' and self.loop > 0
        if inherit and (previous is None or previous.client_id != self.client_id or previous.loop != self.loop-1
                        or previous.layout != self.layout or previous.strategy != self.strategy):
            raise ValueError('Persistent rank-band coefficients require the same client and previous round layer/rank layout')
        self.values = {}
        for name, layer in self.layers.items():
            count = len(bands[name])-1
            u, _ = factor_parameters(name, layer)
            values = (previous.values[name].detach().to(u).clone() if inherit
                      else u.new_ones(count)).requires_grad_(count > 0)
            attach_band_values(layer, self.layout[name]['bounds'], values)
            self.values[name] = values
        self.params = [v for v in self.values.values() if v.numel()]
        self.optimizer = torch.optim.SGD(self.params, lr=self.lr, momentum=0., weight_decay=0.) if self.params else None
        self.initial = {name: values.detach().tolist() for name, values in self.values.items()}
        self.start = dict(self.initial)
        self.source_completed_train_count = self.loop if inherit else None
        self.abs_grad = {n: torch.zeros_like(v) for n, v in self.values.items() if v.numel()}
        self.hits = {n: torch.zeros((2,v.numel()), dtype=torch.int64, device=v.device)
                     for n, v in self.values.items() if v.numel()}
        self.steps = 0
        self.rows = []

    def zero_grad(self):
        if self.optimizer is not None:
            self.optimizer.zero_grad()

    @torch.no_grad()
    def step(self):
        if self.optimizer is None:
            return
        for name in self.abs_grad:
            self.abs_grad[name].add_(self.values[name].grad.abs())
        self.optimizer.step()
        for name, hits in self.hits.items():
            v = self.values[name]
            hits[0].add_(v <= self.low)
            hits[1].add_(v >= self.high)
            v.clamp_(self.low, self.high)
        self.steps += 1

    @torch.no_grad()
    def after_epoch(self, epoch):
        if not self.steps:
            return
        for name in self.abs_grad:
            end = self.values[name].tolist()
            gradients = (self.abs_grad[name]/self.steps).tolist()
            lower, upper = self.hits[name].tolist()
            for j, b in enumerate(self.band_slots[name][1:]):
                self.rows.append(dict(layer=name, epoch=epoch, **b, initial_coefficient=self.initial[name][j],
                    epoch_start_coefficient=self.start[name][j], coefficient=end[j],
                    coefficient_minus_one=end[j]-1., absolute_deviation_from_one=abs(end[j]-1.),
                    mean_abs_gradient_after_clip=gradients[j],
                    lower_limit_steps=lower[j], upper_limit_steps=upper[j], steps=self.steps,
                    source_completed_train_count=self.source_completed_train_count))
            self.start[name] = end
            self.abs_grad[name].zero_()
            self.hits[name].zero_()
        self.steps = 0

    def checkpoint(self):
        return dict(version=1, representation='unscaled_factors_plus_private_coefficients',
                    client_id=self.client_id, completed_train_count=self.loop+1, mode=self.strategy,
                    bounds=[self.low, self.high], lr=self.lr, layout=self.layout,
                    values={name: values.detach().cpu().clone() for name, values in self.values.items()})


def restore_checkpoint(model, payload):
    state = payload[KEY]
    if (state['version'] != 1 or state['representation'] != 'unscaled_factors_plus_private_coefficients'
            or state['mode'] not in BAND_MODES or state['client_id'] != payload['client_id']
            or state['completed_train_count'] != payload['completed_train_count']
            or set(state['layout']) != set(DEFAULT_FACTORIZED_LAYERS)
            or set(state['values']) != set(DEFAULT_FACTORIZED_LAYERS)):
        raise ValueError('Invalid private rank-band checkpoint identity')
    low, high = state['bounds']
    if not math.isfinite(low) or not math.isfinite(high) or not 0 < low <= 1 <= high or low >= high:
        raise ValueError('Invalid private rank-band bounds')
    for name, spec in state['layout'].items():
        layer = model.get_submodule(name)
        u, v = factor_parameters(name, layer)
        coefficients = state['values'][name].to(u)
        if (spec['factor_shapes'] != [list(u.shape), list(v.shape)] or spec['max_rank'] != layer.max_rank
                or coefficients.ndim != 1 or not torch.isfinite(coefficients).all()
                or ((coefficients < low) | (coefficients > high)).any()):
            raise ValueError(f'Invalid private coefficients for {name}')
        attach_band_values(layer, spec['bounds'], coefficients)


@contextmanager
def unit_bands(model):
    held = [(layer, getattr(layer, LAYER_STATE)) for layer in model.modules() if hasattr(layer, LAYER_STATE)]
    try:
        for layer, _ in held:
            delattr(layer, LAYER_STATE)
        yield
    finally:
        for layer, state in held:
            setattr(layer, LAYER_STATE, state)


class TailClip:
    def __init__(self, model, bands, strength):
        self.layers = {name: (factor_parameters(name, model.get_submodule(name)), rows)
                       for name, rows in bands.items()}
        self.active_layers = [(params, rows) for params, rows in self.layers.values() if len(rows) > 1]
        self.params = [p for params, _ in self.active_layers for p in params]
        self.strength = strength
        self.rows = []
        self.clip_stats = next(model.parameters()).new_zeros(2)
        self.steps = 0

    def extra(self, weighted_clip):
        if not self.params:
            return None
        return torch.autograd.grad(weighted_clip, self.params, retain_graph=True, create_graph=False)

    @torch.no_grad()
    def add(self, gradients, epoch, sample):
        by_param = dict(zip(self.params, gradients))
        for name, ((u, v), bands) in self.layers.items():
            for b in bands:
                a, z = b['start'], b['end']
                boost = self.strength*(1.-b['coverage'])
                base_u, base_v = u.grad[:, a:z], v.grad[a:z, :]
                extra = None
                if boost:
                    extra = by_param[u][:, a:z], by_param[v][a:z, :]
                if sample:
                    base_norm = torch.stack((base_u.norm(), base_v.norm())).norm()
                    extra_norm = (torch.stack([g.norm() for g in extra]).norm()*boost
                                  if extra is not None else base_norm.new_zeros(()))
                    self.rows.append(dict(epoch=epoch, layer=name, **b, clip_gradient_multiplier=1.+boost,
                                          base_gradient_norm=base_norm, extra_gradient_norm=extra_norm))
                if extra is not None:
                    base_u.add_(extra[0], alpha=boost)
                    base_v.add_(extra[1], alpha=boost)

    @torch.no_grad()
    def observe_clip(self, norm, cap):
        coefficient = (cap/(norm+1e-6)).clamp(max=1.)
        self.clip_stats[0].add_(coefficient)
        self.clip_stats[1].add_(coefficient < 1.)
        self.steps += 1

    def fields(self):
        if not self.steps:
            return {}
        coefficient, triggered = (self.clip_stats/self.steps).tolist()
        return dict(tail_clip_mean_coefficient=coefficient, tail_clip_trigger_rate=triggered)

    def diagnostics(self):
        if not self.rows:
            return []
        names = ('base_gradient_norm', 'extra_gradient_norm')
        norms = torch.stack([r[key] for r in self.rows for key in names]).view(-1, 2).tolist()
        return [dict(row, **dict(zip(names, pair))) for row, pair in zip(self.rows, norms)]
