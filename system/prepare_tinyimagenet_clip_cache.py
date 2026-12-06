"""Generate the K1 TinyImageNet CLIP table in actual ImageFolder label order."""
import argparse
from pathlib import Path

from common.experiment import sha256
from common.image_specs import IMAGE_SPECS
from utils.clip_cache_builder import write_cache
from utils.multi_clip_alignment import PROMPT, validated_mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, required=True, help='Extracted tiny-imagenet-200 directory')
    parser.add_argument('--weights', type=Path, required=True, help='Existing CLIP ViT-B/32 .pt checkpoint')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    from torchvision.datasets import ImageFolder

    raw_root = args.raw_root.resolve(strict=True)
    classes = IMAGE_SPECS['TinyImagenet'].num_classes
    mapping = validated_mapping(ImageFolder(str(raw_root/'train')).class_to_idx, classes)
    words_path = raw_root/'words.txt'
    words = dict(line.split('\t', 1) for line in words_path.read_text(encoding='utf-8').splitlines() if line)
    names = []
    for wnid in sorted(mapping, key=mapping.get):
        name = words.get(wnid, '').split(',', 1)[0].strip()
        if not name:
            raise ValueError(f'No class name for {wnid} in {words_path}')
        names.append(dict(label=mapping[wnid], wnid=wnid, name=name, prompt=PROMPT.format(name)))

    source = f'ImageFolder.class_to_idx from {raw_root/"train"}; first synonym in {words_path}'
    write_cache(output=args.output, weights=args.weights, device=args.device, dataset='TinyImagenet',
                mapping=mapping, source=source, classes=names, source_hashes=dict(words_sha256=sha256(words_path)))


if __name__ == '__main__':
    main()
