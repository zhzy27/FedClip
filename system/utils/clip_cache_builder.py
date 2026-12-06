"""Encode fixed CLIP text anchors and export their label mapping."""
import io
import json

from common.experiment import sha256
from utils.multi_clip_alignment import CLIP_MODEL, PROMPT, mapping_sha256


def write_cache(*, output, weights, device, dataset, mapping, source, classes, source_hashes):
    import clip
    import torch

    output = output.resolve()
    manifest = output.with_suffix('.mapping.json')
    if output.suffix != '.pt' or output.exists() or manifest.exists():
        raise ValueError('Choose an unused .pt output path with no existing mapping manifest')
    weights = weights.resolve(strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    model, _ = clip.load(str(weights), device=device)
    with torch.inference_mode():
        tokens = clip.tokenize([row['prompt'] for row in classes]).to(device)
        features = model.encode_text(tokens).cpu()
    norms = features.norm(dim=-1, keepdim=True)
    if features.shape != (len(mapping), 512) or not torch.isfinite(features).all() or not (norms > 0).all():
        raise ValueError('Invalid ViT-B/32 text embeddings')

    provenance = dict(dataset=dataset, class_to_idx=mapping, mapping_source=source)
    packet = io.BytesIO()
    torch.save(dict(provenance, text_features=features, text_features_norm=features/norms), packet)
    with output.open('xb') as stream:
        stream.write(packet.getbuffer())
    with manifest.open('x', encoding='utf-8') as stream:
        json.dump(dict(provenance, model=CLIP_MODEL, prompt_template=PROMPT, cache_path=str(output),
                       cache_sha256=sha256(output), weights_sha256=sha256(weights),
                       mapping_sha256=mapping_sha256(mapping), classes=classes, **source_hashes),
                  stream, indent=2, ensure_ascii=False)
    print(f'Wrote {output} and {manifest}')
