"""Generate the K1 TinyImageNet CLIP table in actual ImageFolder label order."""
import argparse
import io
import json
from pathlib import Path

from common.experiment import sha256
from common.image_specs import IMAGE_SPECS
from utils.multi_clip_alignment import CLIP_MODEL, PROMPT, mapping_sha256, validated_mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, required=True, help='Extracted tiny-imagenet-200 directory')
    parser.add_argument('--weights', type=Path, required=True, help='Existing CLIP ViT-B/32 .pt checkpoint')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    import clip
    import torch
    from torchvision.datasets import ImageFolder

    raw_root = args.raw_root.resolve(strict=True)
    weights = args.weights.resolve(strict=True)
    output = args.output.resolve()
    manifest = output.with_suffix('.mapping.json')
    if output.suffix != '.pt' or output.exists() or manifest.exists():
        raise ValueError('Choose an unused .pt output path with no existing mapping manifest')
    output.parent.mkdir(parents=True, exist_ok=True)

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

    model, _ = clip.load(str(weights), device=args.device)
    with torch.inference_mode():
        tokens = clip.tokenize([row['prompt'] for row in names]).to(args.device)
        features = model.encode_text(tokens).cpu()
    norms = features.norm(dim=-1, keepdim=True)
    if features.shape != (classes, 512) or not torch.isfinite(features).all() or not (norms > 0).all():
        raise ValueError('Invalid ViT-B/32 text embeddings')
    source = f'ImageFolder.class_to_idx from {raw_root/"train"}; first synonym in {words_path}'
    provenance = dict(dataset='TinyImagenet', class_to_idx=mapping, mapping_source=source)
    packet = io.BytesIO()
    torch.save(dict(provenance, text_features=features, text_features_norm=features/norms), packet)
    with output.open('xb') as stream:
        stream.write(packet.getbuffer())
    with manifest.open('x', encoding='utf-8') as stream:
        json.dump(dict(provenance, model=CLIP_MODEL, prompt_template=PROMPT, cache_path=str(output),
                       cache_sha256=sha256(output), weights_sha256=sha256(weights), words_sha256=sha256(words_path),
                       mapping_sha256=mapping_sha256(mapping), classes=names), stream, indent=2, ensure_ascii=False)
    print(f'Wrote {output} and {manifest}')


if __name__ == '__main__':
    main()
