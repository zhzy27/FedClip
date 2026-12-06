"""Generate fixed CIFAR-100 CLIP anchors in the original fine-label index order."""
import argparse
from pathlib import Path

from common.experiment import sha256
from common.image_specs import IMAGE_SPECS
from utils.clip_cache_builder import write_cache
from utils.multi_clip_alignment import CIFAR100_STANDARD_MAPPING_SHA256, PROMPT, cifar_mapping, mapping_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--meta', type=Path, required=True, help='Original cifar-100-python/meta file')
    parser.add_argument('--weights', type=Path, required=True, help='Existing CLIP ViT-B/32 checkpoint')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    meta = args.meta.resolve(strict=True)
    mapping = cifar_mapping(meta, 'Cifar100', IMAGE_SPECS['Cifar100'].num_classes)
    if mapping_sha256(mapping) != CIFAR100_STANDARD_MAPPING_SHA256:
        raise ValueError(f'{meta} does not contain the standard CIFAR-100 fine labels in label ID order')
    rows = [dict(label=label, fine_label=name, name=name.replace('_', ' '),
                 prompt=PROMPT.format(name.replace('_', ' ')))
            for name, label in sorted(mapping.items(), key=lambda item: item[1])]
    write_cache(output=args.output, weights=args.weights, device=args.device, dataset='Cifar100',
                mapping=mapping, source=f'fine_label_names from {meta}', classes=rows,
                source_hashes=dict(meta_sha256=sha256(meta)))


if __name__ == '__main__':
    main()
