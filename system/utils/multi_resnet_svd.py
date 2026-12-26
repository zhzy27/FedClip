"""K1 ResNet families, shared SVD downloads and local rank stages."""
from dataclasses import dataclass
from functools import partial
import time

from flcore.trainmodel import SVD_resnet
from utils.multi_rank_schedule import WeightedRankSchedule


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
                        help='all_factorized or comma-separated residual convolution paths; default: final stage')
    parser.add_argument('--multi_resnet_local_warmup_rounds', type=int, default=0,
                        help='Initial full local-training rounds before ResNet staged freezing')


def warmup_active(args, loop):
    return loop < getattr(args, 'multi_resnet_local_warmup_rounds', 0)


def scheduled_layers(args):
    if getattr(args, 'multi_resnet_local_mode', 'full') == 'full':
        return ()
    architecture = ARCHITECTURES[args.model_family]
    value = getattr(args, 'multi_resnet_schedule_layers', None)
    if value is None:
        return architecture.final_stage_layers
    layers = architecture.layers
    if value == 'all_factorized':
        return layers
    paths = tuple(path.strip() for path in value.split(','))
    if len(set(paths)) != len(paths) or any(path not in layers for path in paths):
        raise ValueError('ResNet schedule layers must be unique residual convolution paths')
    return tuple(path for path in layers if path in paths)


def validate(args):
    mode = getattr(args, 'multi_resnet_local_mode', 'full')
    layers = getattr(args, 'multi_resnet_schedule_layers', None)
    warmup = getattr(args, 'multi_resnet_local_warmup_rounds', 0)
    if type(warmup) is not int or warmup < 0:
        raise ValueError('multi_resnet_local_warmup_rounds must be a nonnegative integer')
    if warmup and getattr(args, 'multi_cnn_local_warmup_rounds', 0):
        raise ValueError('CNN and ResNet local warmup cannot be combined')
    if not enabled(args):
        if mode != 'full' or layers is not None or warmup:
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
    if warmup:
        if warmup >= args.global_rounds + 1:
            raise ValueError('multi_resnet_local_warmup_rounds must be less than global_rounds + 1')
        if (mode != 'staged_weighted_frozen'
                or getattr(args, 'multi_svd_aggregation', 'full_avg') not in ('full_avg', 'previous_tail_fill')):
            raise ValueError('ResNet local warmup requires staged_weighted_frozen with full_avg or previous_tail_fill')
    scheduled_layers(args)


def model_spec(args, rate):
    arch = ARCHITECTURES[args.model_family]
    kwargs = dict(features=list(arch.channels), num_classes=args.num_classes, ratio_LR=rate,
                  norm_layer='layer_norm', has_norm=True, bn_block_num=4)
    if arch.accepts_input_size:
        from common.image_specs import IMAGE_SPECS
        kwargs['input_size'] = IMAGE_SPECS[getattr(args, 'dataset', 'Cifar100')].input_size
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
    mode = getattr(args, 'multi_resnet_local_mode', 'full')
    warmup = getattr(args, 'multi_resnet_local_warmup_rounds', 0)
    return dict(local_mode=mode, local_warmup_rounds=warmup,
                first_staged_train_round=warmup+1 if mode == 'staged_weighted_frozen' else None,
                scheduled_layers=list(scheduled_layers(args)),
                factorized_layers=list(factorized_layers(args)),
                stage_budget='largest remainder of summed new U/V parameter counts',
                optimizer='SGD without momentum or weight decay',
                feature_position=feature_position(args),
                download='one legacy SVD per residual convolution and round, shared across capacities')


def actual_layer_ranks(client):
    return {path: layer['rank'] for path, layer in client.capacity_metadata[0]['layers'].items()}


class Download:
    def __init__(self, layers=LAYERS, *, tail_download=None):
        self.layers = layers
        self.tail_download = tail_download
        self.triplets = {}
        self.svd_seconds = 0.

    def svd(self, path, matrix):
        import torch

        if self.tail_download is not None:
            return self.tail_download.triplet(path, matrix)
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
        if self.tail_download is None:
            triplets = self.triplets
            count = len(triplets)
            svd_seconds = self.svd_seconds
        else:
            # The aggregation owns these tensors until it has applied the fill.
            triplets = self.tail_download.slots
            records = self.tail_download.records.values()
            count = sum(row['svd_calls'] for row in records)
            svd_seconds = sum(row['shared_factor_seconds'] for row in records)
        expected = len(self.layers) if any(client.rank_rate < 1. for client in server.clients) else 0
        if count != expected:
            raise RuntimeError(f'ResNet download used {count} SVDs, expected {expected}')
        server.resnet_download_records.append(dict(
            loop_round=server.loop_round, completed_train_count=server.loop_round+1,
            svd_calls=count, layers=list(triplets), svd_seconds=svd_seconds, download_seconds=elapsed,
            matrix_shapes={path: [u.shape[0], vh.shape[1]] for path, (u, _, vh) in triplets.items()},
            server_aggregation=server.args.multi_svd_aggregation,
            layer_ranks_by_capacity={client.capacity_level: actual_layer_ranks(client) for client in server.clients}))
        self.triplets.clear()


class Schedule(WeightedRankSchedule):
    def __init__(self, client, model, batch_count, optimizer):
        layers = {path: model.get_submodule(path) for path in scheduled_layers(client.args)}
        if not all(isinstance(layer, SVD_resnet.FactorizedConv) for layer in layers.values()):
            raise ValueError('ResNet schedule requires low-rank residual convolutions')
        parameters_per_rank = [layer.dim1 + layer.dim2 for layer in layers.values()]
        super().__init__(client, layers, parameters_per_rank, batch_count, optimizer,
                         '_training_rank_prefix', 'resnet_rank_stages')
