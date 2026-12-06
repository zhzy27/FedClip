"""K1 ResNet families, shared SVD downloads and local rank stages."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
import time

from flcore.trainmodel import SVD_resnet


FAMILY = 'Decom_resnet18_5'
RESNET8_FAMILY = 'Decom_resnet8_5'
DEFAULT_RATES = (.50, .40, .29, .20, .12)


@dataclass(frozen=True)
class Architecture:
    factory: str
    model_type: type
    channels: tuple
    blocks_per_stage: tuple
    feature_position: str
    accepts_input_size: bool = False

    @property
    def layers(self):
        return tuple(f'base.layer_{block}.{conv}' for block in range(sum(self.blocks_per_stage))
                     for conv in ('conv1', 'conv2'))

    @property
    def final_stage_layers(self):
        return self.layers[-2*self.blocks_per_stage[-1]:]


ARCHITECTURES = {
    FAMILY: Architecture('low_rank_resnet18_cifar', SVD_resnet.LOW_RANK_ResNet_CIFAR,
                         (64, 128, 256, 512), (2, 2, 2, 2),
                         'pooled S4 model.base output (model.head input)', accepts_input_size=True),
    RESNET8_FAMILY: Architecture('low_rank_resnet8_cifar_512', SVD_resnet.LOW_RANK_ResNet_CIFAR_512,
                                 (64, 128, 256), (1, 1, 1),
                                 'pooled S3 after 256 -> 512 projection (model.head input)'),
}
MODEL_CLASS = 'flcore.trainmodel.SVD_resnet.LOW_RANK_ResNet_CIFAR'
MODEL_CLASSES = {f'{arch.model_type.__module__}.{arch.model_type.__name__}': arch for arch in ARCHITECTURES.values()}
LAYERS = ARCHITECTURES[FAMILY].layers
S4_LAYERS = ARCHITECTURES[FAMILY].final_stage_layers


def enabled(args):
    return getattr(args, 'multi_svd', False) and getattr(args, 'model_family', None) in ARCHITECTURES


def factorized_layers(args):
    return ARCHITECTURES[args.model_family].layers


def layers_for_model(model):
    arch = MODEL_CLASSES[f'{type(model).__module__}.{type(model).__name__}']
    if len(model.base.layers) != sum(arch.blocks_per_stage):
        raise ValueError('Unexpected number of blocks in K1 ResNet')
    return arch.layers


def feature_position(args):
    return ARCHITECTURES[args.model_family].feature_position


def add_arguments(parser):
    parser.add_argument('--multi_resnet_local_mode', choices=('full', 'staged_weighted_frozen'), default='full')
    parser.add_argument('--multi_resnet_schedule_layers', default=None,
                        help='Comma-separated residual convolution paths; default: final-stage convolutions')


def scheduled_layers(args):
    if getattr(args, 'multi_resnet_local_mode', 'full') == 'full':
        return ()
    architecture = ARCHITECTURES[args.model_family]
    value = getattr(args, 'multi_resnet_schedule_layers', None)
    if value is None:
        return architecture.final_stage_layers
    layers = architecture.layers
    paths = tuple(path.strip() for path in value.split(','))
    if len(set(paths)) != len(paths) or any(path not in layers for path in paths):
        raise ValueError('ResNet schedule layers must be unique residual convolution paths')
    return tuple(path for path in layers if path in paths)


def validate(args):
    mode = getattr(args, 'multi_resnet_local_mode', 'full')
    layers = getattr(args, 'multi_resnet_schedule_layers', None)
    if not enabled(args):
        if mode != 'full' or layers is not None:
            raise ValueError('ResNet scheduling requires --multi_svd with Decom_resnet18_5 or Decom_resnet8_5')
        return
    if (args.num_server_models != 1 or args.join_ratio != 1. or args.multi_group_mode != 'group_avg_only'
            or not getattr(args, 'multi_avg_proto_ablation', False)
            or args.target_head_mode != 'shared' or args.target_local_schedule != 'joint'
            or getattr(args, 'multi_last_epoch_protocol', False)):
        raise ValueError('ResNet SVD requires K1 all-client group_avg_only, shared/joint and --multi_avg_proto_ablation')
    if (getattr(args, 'multi_svd_init', 'dense') != 'dense'
            or getattr(args, 'multi_svd_factorized_layers', None) is not None
            or getattr(args, 'multi_svd_spectral_mode', 'none') != 'none'
            or getattr(args, 'multi_svd_five_diagnostics', 0)
            or getattr(args, 'multi_fc1_tail_scale_strength', 0)
            or getattr(args, 'multi_fc1_local_mode', 'full') != 'full'):
        raise ValueError('ResNet uses the original dense mother and ordinary SVD on all residual convolutions')
    if (args.multi_proto_mode != 'none' or args.multi_proto_lambda != 0
            or getattr(args, 'use_asymmetric_lr', 0) or getattr(args, 'use_loss_specific_u_scaling', 0)):
        raise ValueError('ResNet SVD requires symmetric SGD with prototypes disabled')
    if mode not in ('full', 'staged_weighted_frozen') or (mode == 'full' and layers is not None):
        raise ValueError('ResNet schedule layers apply only to staged_weighted_frozen')
    scheduled_layers(args)


def model_spec(args, rate):
    arch = ARCHITECTURES[args.model_family]
    kwargs = dict(features=list(arch.channels), num_classes=args.num_classes, ratio_LR=rate,
                  norm_layer='layer_norm', has_norm=True, bn_block_num=4)
    if arch.accepts_input_size:
        kwargs['input_size'] = 32
    return dict(model_class=f'{arch.model_type.__module__}.{arch.model_type.__name__}', model_kwargs=kwargs)


def describe_model(args, rate):
    kwargs = model_spec(args, rate)['model_kwargs']
    params = ', '.join(f'{name}={value!r}' if name != 'norm_layer' else 'norm_layer=layer_norm'
                       for name, value in kwargs.items())
    return f'{ARCHITECTURES[args.model_family].factory}({params})'


def create_model(model_class=MODEL_CLASS, **kwargs):
    if kwargs.pop('norm_layer') != 'layer_norm':
        raise ValueError('Multi-SVD ResNet checkpoint requires LayerNorm2d')
    factory = getattr(SVD_resnet, MODEL_CLASSES[model_class].factory)
    return factory(norm_layer=SVD_resnet.layer_norm, **kwargs)


def protocol(args):
    return dict(local_mode=getattr(args, 'multi_resnet_local_mode', 'full'),
                scheduled_layers=list(scheduled_layers(args)),
                factorized_layers=list(factorized_layers(args)),
                stage_budget='largest remainder of summed new U/V parameter counts',
                optimizer='SGD without momentum or weight decay',
                feature_position=feature_position(args),
                download='one legacy SVD per residual convolution and round, shared across capacities')


def actual_layer_ranks(client):
    return {path: layer['rank'] for path, layer in client.capacity_metadata[0]['layers'].items()}


class Download:
    def __init__(self, layers=LAYERS):
        self.layers = layers
        self.triplets = {}
        self.svd_seconds = 0.

    def svd(self, path, matrix):
        import torch

        if path not in self.triplets:
            start = time.perf_counter()
            self.triplets[path] = torch.linalg.svd(matrix, full_matrices=False)
            if matrix.is_cuda:
                torch.cuda.synchronize(matrix.device)
            self.svd_seconds += time.perf_counter() - start
        return self.triplets[path]

    def decompose(self, model, rate):
        from flcore.trainmodel.SVD_resnet import Decom_COV

        if rate < 1.:
            for path in self.layers:
                parent, leaf = path.rsplit('.', 1)
                block = model.get_submodule(parent)
                setattr(block, leaf, Decom_COV(getattr(block, leaf), rate, svd_provider=partial(self.svd, path)))
                block.rank_rate = rate
        model.base.ratio_LR = model.ratio_LR = rate

    def record(self, server, elapsed):
        count = len(self.triplets)
        expected = len(self.layers) if any(client.rank_rate < 1. for client in server.clients) else 0
        if count != expected:
            raise RuntimeError(f'ResNet download used {count} SVDs, expected {expected}')
        server.resnet_download_records.append(dict(
            loop_round=server.loop_round, completed_train_count=server.loop_round+1,
            svd_calls=count, layers=list(self.triplets), svd_seconds=self.svd_seconds, download_seconds=elapsed,
            server_aggregation=server.args.multi_svd_aggregation,
            layer_ranks_by_capacity={client.capacity_level: actual_layer_ranks(client) for client in server.clients}))
        self.triplets.clear()


class Schedule:
    def __init__(self, client, model, batch_count, optimizer):
        from flcore.trainmodel.SVD_resnet import FactorizedConv
        from utils.multi_fc1_rank import batch_plan

        args = client.args
        self.layers = {path: model.get_submodule(path) for path in scheduled_layers(args)}
        for group in optimizer.param_groups:
            if group['momentum'] or group['weight_decay']:
                raise ValueError('ResNet rank freezing requires zero momentum and weight decay')
        if not all(isinstance(layer, FactorizedConv) for layer in self.layers.values()):
            raise ValueError('ResNet schedule requires low-rank residual convolutions')
        rates = args.multi_svd_effective_ratios
        assigned = {rates[level] for level in args.multi_svd_effective_assignment if rates[level] <= client.rank_rate}
        ranks = list(dict.fromkeys(tuple(max(1, round(rate * layer.max_rank)) for layer in self.layers.values())
                                  for rate in sorted(assigned)))
        if ranks[-1] != tuple(layer.rank for layer in self.layers.values()):
            raise RuntimeError('ResNet final stage does not match assigned ranks')
        cost = [sum(rank * (layer.dim1 + layer.dim2) for rank, layer in zip(stage, self.layers.values()))
                for stage in ranks]
        budget, counts = batch_plan('staged_weighted_frozen', cost, client.local_epochs * batch_count, seed=0)
        self.plan = {size: dict(zip(self.layers, stage)) for size, stage in zip(cost, ranks)}
        self.plan[0] = dict.fromkeys(self.layers, 0)
        self.budget = budget
        self.stages = []
        self.stage_by_cost = {}
        previous_size = frozen_size = done = 0
        for size, count in zip(cost, counts):
            stage = dict(first_step=done+1 if count else None, last_step=done+count if count else None,
                         batch_count=count, actual_batches=0, sample_visits=0, new_factor_parameters=size-previous_size,
                         active_ranks=self.plan[size], frozen_prefix_ranks=self.plan[frozen_size])
            self.stages.append(stage)
            self.stage_by_cost[size] = stage
            previous_size = size
            if count:
                frozen_size = size
                done += count

    @contextmanager
    def batch(self, step):
        active, frozen = (self.plan[size] for size in self.budget[step])
        with ExitStack() as stack:
            for path, layer in self.layers.items():
                if active[path] == layer.rank and not frozen[path]:
                    continue
                layer._training_rank_prefix = (active[path], frozen[path])
                stack.callback(delattr, layer, '_training_rank_prefix')
            yield

    def observe(self, step, samples, ce):
        stage = self.stage_by_cost[self.budget[step][0]]
        stage['actual_batches'] += 1
        stage['sample_visits'] += samples

    def fields(self, steps):
        if steps != len(self.budget) or any(s['actual_batches'] != s['batch_count'] for s in self.stages):
            raise RuntimeError('Actual ResNet SGD batches do not match the stage budget')
        return dict(resnet_rank_stages=self.stages)
