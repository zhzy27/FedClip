"""K1 ResNet-18 downloads and local rank stages."""
from contextlib import ExitStack, contextmanager
from functools import partial
import time

FAMILY = 'Decom_resnet18_5'
MODEL_CLASS = 'flcore.trainmodel.SVD_resnet.LOW_RANK_ResNet_CIFAR'
DEFAULT_RATES = (.50, .40, .29, .20, .12)
LAYERS = tuple(f'base.layer_{block}.{conv}' for block in range(8) for conv in ('conv1', 'conv2'))
S4_LAYERS = LAYERS[-4:]


def enabled(args):
    return getattr(args, 'multi_svd', False) and getattr(args, 'model_family', None) == FAMILY


def add_arguments(parser):
    parser.add_argument('--multi_resnet_local_mode', choices=('full', 'staged_weighted_frozen'), default='full')
    parser.add_argument('--multi_resnet_schedule_layers', default=None,
                        help='Comma-separated residual convolution paths; default: four S4 convolutions')


def scheduled_layers(args):
    if getattr(args, 'multi_resnet_local_mode', 'full') == 'full':
        return ()
    value = getattr(args, 'multi_resnet_schedule_layers', None)
    if value is None:
        return S4_LAYERS
    paths = tuple(path.strip() for path in value.split(','))
    if len(set(paths)) != len(paths) or any(path not in LAYERS for path in paths):
        raise ValueError('ResNet schedule layers must be unique residual convolution paths')
    return tuple(path for path in LAYERS if path in paths)


def validate(args):
    mode = getattr(args, 'multi_resnet_local_mode', 'full')
    layers = getattr(args, 'multi_resnet_schedule_layers', None)
    if not enabled(args):
        if mode != 'full' or layers is not None:
            raise ValueError('ResNet scheduling requires --multi_svd -m Decom_resnet18_5')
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
    return dict(model_class=MODEL_CLASS, model_kwargs=dict(
        features=[64, 128, 256, 512], num_classes=args.num_classes, ratio_LR=rate,
        input_size=32, norm_layer='layer_norm', has_norm=True, bn_block_num=4))


def create_model(**kwargs):
    from flcore.trainmodel.SVD_resnet import layer_norm, low_rank_resnet18_cifar

    if kwargs.pop('norm_layer') != 'layer_norm':
        raise ValueError('Multi-SVD ResNet checkpoint requires LayerNorm2d')
    return low_rank_resnet18_cifar(norm_layer=layer_norm, **kwargs)


def protocol(args):
    return dict(local_mode=getattr(args, 'multi_resnet_local_mode', 'full'),
                scheduled_layers=list(scheduled_layers(args)),
                stage_budget='largest remainder of summed new U/V parameter counts',
                optimizer='SGD without momentum or weight decay',
                feature_position='pooled S4, before head',
                download='one legacy SVD per residual convolution and round, shared across capacities')


class Download:
    def __init__(self):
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
            for path in LAYERS:
                parent, leaf = path.rsplit('.', 1)
                block = model.get_submodule(parent)
                setattr(block, leaf, Decom_COV(getattr(block, leaf), rate, svd_provider=partial(self.svd, path)))
                block.rank_rate = rate
        model.base.ratio_LR = model.ratio_LR = rate

    def record(self, server, elapsed):
        count = len(self.triplets)
        expected = len(LAYERS) if any(client.rank_rate < 1. for client in server.clients) else 0
        if count != expected:
            raise RuntimeError(f'ResNet download used {count} SVDs, expected {expected}')
        server.resnet_download_records.append(dict(
            loop_round=server.loop_round, completed_train_count=server.loop_round+1,
            svd_calls=count, layers=list(self.triplets), svd_seconds=self.svd_seconds, download_seconds=elapsed))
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
