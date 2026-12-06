"""Fixed CLIP text anchors for the K1 training loop."""
from functools import lru_cache
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path


CACHE_DIR = Path(__file__).parent / 'clip_weights/text_features_cache'
CLIP_MODEL = 'ViT-B/32'
PROMPT = 'a photo of {}'
DEFAULT_CACHE = CACHE_DIR / 'Cifar100_ViT-B-32_a_photo_of_OBJ.pt'
DEFAULT_CACHES = {
    'Cifar100': DEFAULT_CACHE,
    'Cifar10': CACHE_DIR / 'Cifar10_ViT-B-32_a_photo_of_OBJ.pt',
    'TinyImagenet': CACHE_DIR / 'TinyImagenet_ImageFolder_ViT-B-32_a_photo_of_OBJ.pt',
}
CIFAR10_CLASS_TO_IDX = {name: idx for idx, name in enumerate((
    'airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'
))}


def add_arguments(parser):
    parser.add_argument('--multi_clip_mse_lambda', type=float, default=0.,
                        help='Weight of legacy CLIP text MSE on raw base output; zero disables')
    parser.add_argument('--multi_clip_text_cache', default=None,
                        help='Path to the ViT-B/32 text cache for this dataset and label mapping')


def validate(args):
    from utils.multi_resnet_svd import enabled as resnet_enabled
    from utils.multi_group_svd import k1_cnn_image_spec

    coefficient = getattr(args, 'multi_clip_mse_lambda', 0.)
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError('multi_clip_mse_lambda must be finite and nonnegative')
    if not coefficient:
        return
    legacy_model = (args.dataset == 'Cifar100' and args.num_classes == 100
                    and (args.model_family == 'Decom_CNN-5-512' or resnet_enabled(args)))
    spec = k1_cnn_image_spec(args)
    if (args.algorithm != 'FedMultiGroupProj' or not getattr(args, 'multi_avg_proto_ablation', False)
            or args.num_server_models != 1
            or not (legacy_model or (spec is not None and args.num_classes == spec.num_classes))):
        raise ValueError('CLIP text MSE requires a supported K1 FedMultiGroupProj model and dataset')
    if args.multi_proto_mode != 'none' or args.multi_proto_lambda != 0:
        raise ValueError('CLIP alignment requires prototypes to be disabled')
    if getattr(args, 'use_asymmetric_lr', 0) or getattr(args, 'use_loss_specific_u_scaling', 0):
        raise ValueError('CLIP alignment requires symmetric SGD and no loss-specific U gradient scaling')
    if args.multi_proto_diagnostics and args.multi_proto_feature != 'base_output':
        raise ValueError('With CLIP and feature diagnostics enabled, set --multi_proto_feature base_output')


def validated_mapping(mapping, num_classes):
    if (not isinstance(mapping, dict) or len(mapping) != num_classes
            or any(not isinstance(name, str) or not name or type(idx) is not int for name, idx in mapping.items())
            or set(mapping.values()) != set(range(num_classes))):
        raise ValueError(f'class_to_idx must map {num_classes} class IDs to a permutation of labels 0..{num_classes-1}')
    return mapping


def mapping_sha256(mapping):
    return hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@lru_cache(maxsize=None)
def _read_cache(path, num_classes):
    import torch

    try:
        content = path.read_bytes()
    except FileNotFoundError as error:
        raise FileNotFoundError(f'CLIP cache missing: {path}. Supply an existing matching --multi_clip_text_cache. '
                                'Use prepare_tinyimagenet_clip_cache.py for the ImageFolder-ordered TinyImageNet table.') from error
    packet = torch.load(BytesIO(content), map_location='cpu', weights_only=True)
    table = packet.get('text_features') if isinstance(packet, dict) else None
    if not isinstance(table, torch.Tensor) or table.shape != (num_classes, 512) or not table.is_floating_point():
        raise ValueError(f'CLIP cache {path} must contain floating text_features with shape [{num_classes}, 512]')
    raw_dtype = str(table.dtype)
    table = table.detach().float()  # The legacy CNN client uses raw text_features.float().
    if not torch.isfinite(table).all():
        raise ValueError(f'CLIP cache {path} contains nonfinite text features')
    receipt = dict(model=CLIP_MODEL, prompt_template=PROMPT, cache_path=str(path),
                   cache_sha256=hashlib.sha256(content).hexdigest(), cache_key='text_features',
                   cache_dtype=raw_dtype, training_dtype=str(table.dtype), shape=list(table.shape),
                   feature_position='base_output', reduction='mean over batch and 512 features',
                   first_training_round=1)
    return table, receipt, {k: packet[k] for k in ('dataset', 'class_to_idx', 'mapping_source') if k in packet}


def _partition_mapping(args, data):
    if 'class_to_idx' in data['config']:
        return (validated_mapping(data['config']['class_to_idx'], args.num_classes),
                f"{data['config_path']} class_to_idx")
    if args.dataset == 'Cifar10':
        return CIFAR10_CLASS_TO_IDX, 'torchvision CIFAR10 label_names order'
    if args.dataset == 'TinyImagenet':
        train = Path(data['directory']) / 'rawdata/tiny-imagenet-200/train'
        if train.is_dir():
            # Match torchvision.datasets.folder.find_classes without walking every image.
            wnids = sorted(path.name for path in train.iterdir() if path.is_dir())
            return (validated_mapping({wnid: idx for idx, wnid in enumerate(wnids)}, args.num_classes),
                    f'ImageFolder.class_to_idx from {train}')
    return None, None


def cache_for_dataset(args, data):
    path = Path(getattr(args, 'multi_clip_text_cache', None) or DEFAULT_CACHES[args.dataset]).expanduser().resolve()
    table, receipt, metadata = _read_cache(path, args.num_classes)
    if metadata.get('dataset', args.dataset) != args.dataset:
        raise ValueError(f'CLIP cache dataset differs from -data {args.dataset}: {path}')
    mapping = metadata.get('class_to_idx')
    if mapping is not None:
        validated_mapping(mapping, args.num_classes)
    elif args.dataset == 'TinyImagenet':
        raise ValueError('TinyImageNet CLIP cache requires a WNID class_to_idx table in ImageFolder label order')
    elif args.dataset == 'Cifar10':
        mapping = CIFAR10_CLASS_TO_IDX
    expected, source = _partition_mapping(args, data)
    if expected is not None and mapping != expected:
        raise ValueError(f'CLIP cache label mapping differs from {source}; supply the matching --multi_clip_text_cache')
    if args.dataset == 'Cifar100' and mapping is None:
        cache_source = 'legacy get_clip_text_encoder.DATASET_CLASSES[cifar100] row order'
    else:
        cache_source = metadata.get('mapping_source') or ('legacy CIFAR-10 label_names order'
                                                          if args.dataset == 'Cifar10' else 'cache class_to_idx')
    return table, dict(receipt, dataset=args.dataset, mapping_source=cache_source,
                       partition_mapping_source=source, mapping_sha256=mapping_sha256(mapping) if mapping else None,
                       label_indexing=f'cache row indexed directly by the {args.dataset} label')


def initialize(server, model):
    from utils.multi_group_svd import classifier
    from utils import multi_resnet_svd as resnet

    args = server.args
    validate(args)
    coefficient = getattr(args, 'multi_clip_mse_lambda', 0.)
    if not coefficient:
        return
    head = classifier(model)
    if (head.out_features, head.in_features) != (args.num_classes, 512):
        raise ValueError(f'CLIP alignment requires a 512-feature, {args.num_classes}-class classifier')
    table, receipt = cache_for_dataset(args, server.data_manifest)
    anchors = table.to(server.device)
    for client in server.clients:
        client.clip_text_anchors = anchors
    server.clip_alignment = dict(receipt, coefficient=coefficient)
    if resnet.enabled(args):
        server.clip_alignment['feature_position'] = resnet.feature_position(args)
    print(f'[CLIPTextAlignment] lambda={coefficient} cache={receipt["cache_path"]} sha256={receipt["cache_sha256"]}')
