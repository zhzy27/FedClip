"""Fixed CLIP text anchors for the K1 training loop."""
from functools import lru_cache
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import pickle


CACHE_DIR = Path(__file__).parent / 'clip_weights/text_features_cache'
CLIP_MODEL = 'ViT-B/32'
PROMPT = 'a photo of {}'
DEFAULT_CACHE = CACHE_DIR / 'Cifar100_ViT-B-32_a_photo_of_OBJ.pt'
DEFAULT_CACHES = {
    'Cifar100': DEFAULT_CACHE,
    'Cifar10': CACHE_DIR / 'Cifar10_ViT-B-32_a_photo_of_OBJ.pt',
    'TinyImagenet': CACHE_DIR / 'TinyImagenet_ImageFolder_ViT-B-32_a_photo_of_OBJ.pt',
}
CIFAR_METADATA = {
    'Cifar100': ('cifar-100-python/meta', 'fine_label_names'),
    'Cifar10': ('cifar-10-batches-py/batches.meta', 'label_names'),
}
CIFAR100_STANDARD_MAPPING_SHA256 = '70d184df3b3f63bf8609107a5891576aa2d0c95e8afea45a197281d4b3633597'
CIFAR100_HISTORICAL_MAPPING_SHA256 = '80796a342f1df3d59f8e0bdb8e93674cc61a872214c4d7fa9be80eaabc83df88'
# Only these audited files predate dataset and class_to_idx metadata.
METADATA_FREE_CACHE_SHA256 = {
    'Cifar100': '840203dee03d1fbae7ebc2cb210a6af3bc1126a4da6b030df8a6fc42b2fd66a8',
    'Cifar10': '771d008513a3da409eddd2792f9bed73689879d6cc8fbb07d402a8e4c7eb0f14',
}
CIFAR10_CLASS_TO_IDX = {name: idx for idx, name in enumerate((
    'airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'
))}


def add_arguments(parser):
    parser.add_argument('--multi_clip_mse_lambda', type=float, default=0.,
                        help='Weight of legacy CLIP text MSE on raw base output; zero disables')
    parser.add_argument('--multi_clip_text_cache', default=None,
                        help='Path to the ViT-B/32 text cache for this dataset and label mapping')
    parser.add_argument('--multi_clip_class_mapping', default=None,
                        help='Independent label mapping JSON for the data partition (class_to_idx object)')


def validate(args):
    from utils.multi_resnet_svd import enabled as resnet_enabled
    from utils.multi_group_svd import k1_image_spec

    coefficient = getattr(args, 'multi_clip_mse_lambda', 0.)
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError('multi_clip_mse_lambda must be finite and nonnegative')
    if not coefficient:
        return
    legacy_model = (args.dataset == 'Cifar100' and args.num_classes == 100
                    and (args.model_family == 'Decom_CNN-5-512' or resnet_enabled(args)))
    spec = k1_image_spec(args)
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


class _CIFARMetadataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'Unexpected global {module}.{name} in CIFAR label metadata')


def cifar_mapping(path, dataset, num_classes):
    _, key = CIFAR_METADATA[dataset]
    try:
        with path.open('rb') as stream:
            names = _CIFARMetadataUnpickler(stream, encoding='latin1').load()[key]
        if not isinstance(names, (list, tuple)):
            raise TypeError(f'{key} is not a list of label names')
        return validated_mapping({name: idx for idx, name in enumerate(names)}, num_classes)
    except (OSError, KeyError, TypeError, ValueError, EOFError, pickle.UnpicklingError) as error:
        raise ValueError(f'Invalid CIFAR label metadata {path}: {error}') from error


@lru_cache(maxsize=None)
def _read_cache(path, num_classes):
    import torch

    try:
        content = path.read_bytes()
    except FileNotFoundError as error:
        raise FileNotFoundError(f'CLIP cache missing: {path}. Supply an existing matching --multi_clip_text_cache.') from error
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


def _mapping_file(path, args):
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(payload, dict):
            raise ValueError('expected a JSON object')
        if payload.get('dataset', args.dataset) != args.dataset:
            raise ValueError(f'dataset must be {args.dataset}')
        mapping = validated_mapping(payload.get('class_to_idx'), args.num_classes)
        if 'mapping_sha256' in payload and payload['mapping_sha256'] != mapping_sha256(mapping):
            raise ValueError('mapping_sha256 does not match class_to_idx')
        return mapping
    except (OSError, ValueError) as error:
        raise ValueError(f'Invalid partition label mapping file {path}: {error}') from error


def _partition_mapping(args, data):
    config = data['config']
    config_path = Path(data['config_path'])
    directory = Path(data['directory'])
    mappings = []
    if 'class_to_idx' in config:
        mappings.append((validated_mapping(config['class_to_idx'], args.num_classes),
                         f'{config_path} class_to_idx'))
    if 'class_mapping_file' in config:
        reference = config['class_mapping_file']
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f'{config_path} class_mapping_file must be a nonempty path')
        path = (config_path.parent / Path(reference).expanduser()).resolve()
        mappings.append((_mapping_file(path, args), f'{path} via {config_path} class_mapping_file'))
    if getattr(args, 'multi_clip_class_mapping', None):
        path = Path(args.multi_clip_class_mapping).expanduser().resolve()
        mappings.append((_mapping_file(path, args), f'{path} via --multi_clip_class_mapping'))
    for raw in (directory/'rawdata', directory.parent/'rawdata'):
        if args.dataset in CIFAR_METADATA:
            filename, key = CIFAR_METADATA[args.dataset]
            path = raw/filename
            if path.is_file():
                mappings.append((cifar_mapping(path, args.dataset, args.num_classes), f'{path} {key}'))
        elif args.dataset == 'TinyImagenet':
            train = raw/'tiny-imagenet-200/train'
            if train.is_dir():
                # Match torchvision.datasets.folder.find_classes without walking every image.
                wnids = sorted(path.name for path in train.iterdir() if path.is_dir())
                mapping = validated_mapping({wnid: idx for idx, wnid in enumerate(wnids)}, args.num_classes)
                mappings.append((mapping, f'ImageFolder.class_to_idx from {train}'))
    if not mappings:
        raise ValueError(f'No independent partition label mapping for {args.dataset} at {directory}. '
                         'Provide class_to_idx or class_mapping_file in config.json, '
                         '--multi_clip_class_mapping, or the original dataset label metadata.')
    expected, source = mappings[0]
    for mapping, other_source in mappings[1:]:
        if mapping != expected:
            raise ValueError(f'Conflicting partition label mappings: {source} and {other_source}')
    return expected, source


def cache_for_dataset(args, data):
    path = Path(getattr(args, 'multi_clip_text_cache', None) or DEFAULT_CACHES[args.dataset]).expanduser().resolve()
    table, receipt, metadata = _read_cache(path, args.num_classes)
    expected, source = _partition_mapping(args, data)
    expected_hash = mapping_sha256(expected)
    legacy = receipt['cache_sha256'] == METADATA_FREE_CACHE_SHA256.get(args.dataset)
    historical = legacy and args.dataset == 'Cifar100'
    if historical:
        if getattr(args, 'join_ratio', 1.) != 1.:
            raise ValueError('Partial participation requires the corrected CIFAR-100 fine-label cache')
        if expected_hash != CIFAR100_STANDARD_MAPPING_SHA256:
            raise ValueError(f'Historical CIFAR-100 CLIP cache requires standard CIFAR-100 labels; differs from {source}')
        cache_source = 'historical get_clip_text_encoder.DATASET_CLASSES[cifar100] row order'
        cache_mapping_hash = CIFAR100_HISTORICAL_MAPPING_SHA256
        label_indexing = 'historical class order: cache row indexed by CIFAR-100 label despite the mismatch'
    elif legacy:
        if expected != CIFAR10_CLASS_TO_IDX:
            raise ValueError(f'CLIP cache label mapping differs from {source}; supply the matching --multi_clip_text_cache')
        cache_source = 'verified CIFAR-10 legacy cache SHA-256 and standard label_names order'
        cache_mapping_hash = expected_hash
        label_indexing = 'cache row indexed directly by the Cifar10 label'
    else:
        if 'dataset' not in metadata or 'class_to_idx' not in metadata:
            raise ValueError(f'Custom CLIP cache {path} requires dataset and complete class_to_idx '
                             '(WNID keys for TinyImageNet)')
        if metadata['dataset'] != args.dataset:
            raise ValueError(f'CLIP cache dataset differs from -data {args.dataset}: {path}')
        mapping = validated_mapping(metadata['class_to_idx'], args.num_classes)
        if mapping != expected:
            raise ValueError(f'CLIP cache label mapping differs from {source}; supply the matching --multi_clip_text_cache')
        cache_source = metadata.get('mapping_source') or 'cache class_to_idx'
        cache_mapping_hash = mapping_sha256(mapping)
        label_indexing = f'cache row indexed directly by the {args.dataset} label'
    return table, dict(receipt, dataset=args.dataset, mapping_source=cache_source,
                       partition_mapping_source=source, mapping_sha256=cache_mapping_hash,
                       partition_mapping_sha256=expected_hash, label_mapping_verified=not historical,
                       legacy_cache_compatibility=legacy, historical_compatibility=historical,
                       label_indexing=label_indexing)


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
    print(f'[CLIPTextAlignment] mapping={receipt["mapping_sha256"]} '
          f'partition_mapping={receipt["partition_mapping_sha256"]} source={receipt["partition_mapping_source"]} '
          f'historical_compatibility={receipt["historical_compatibility"]}')
    if receipt['historical_compatibility']:
        print('[CLIPTextAlignment] Historical CIFAR-100 class order differs from the dataset label order.')
