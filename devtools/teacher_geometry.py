"""N3's teacher row: a frozen vision teacher's COCO-1000 image features against the base
language model's text-only caption states, in geometry_stats.py's input format.

Each image goes through the teacher at the arms' 256-patch NaFlex budget, and its feature
is the mean of the final patch tokens over valid patches (`--feature mean`, what Stage-1
distils toward) or the attention-pooled embedding (`--feature pooler`). Each reference
caption goes through the base language model alone, and its state per layer is the mean
over caption tokens through the final RMSNorm, as geometry_eval.py pools the arms'
text-only caption states. The output geometry_features.npz holds `pooled_tower` and
`pooled_caption`, so geometry_stats.py --teacher <name>=<dir> reports the CKA and mutual
k-NN of the teacher against every caption layer with the arms' image draws.

  python devtools/teacher_geometry.py --output-dir <dir> \\
      [--teacher google/siglip2-so400m-patch16-naflex] [--language-model Qwen/Qwen3-0.6B] \\
      [--feature mean|pooler] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from geometry_eval import linear_cka, mutual_knn, write_json


@torch.inference_mode()
def teacher_features(name: str, images: list[Path], feature: str, max_patches: int, device):
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name, torch_dtype=torch.float32).vision_model.to(device)
    model.eval()
    pooled = []
    for index, path in enumerate(images):
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        inputs = processor.image_processor(
            images=[image], max_num_patches=max_patches, return_tensors="pt"
        ).to(device)
        out = model(
            pixel_values=inputs["pixel_values"],
            pixel_attention_mask=inputs["pixel_attention_mask"],
            spatial_shapes=inputs["spatial_shapes"],
        )
        if feature == "pooler":
            pooled.append(out.pooler_output[0].float().cpu().numpy())
        else:
            mask = inputs["pixel_attention_mask"][0].bool()
            pooled.append(out.last_hidden_state[0][mask].float().mean(0).cpu().numpy())
        if (index + 1) % 200 == 0:
            print(f"[teacher] {index + 1}/{len(images)}", flush=True)
    return np.stack(pooled)


@torch.inference_mode()
def caption_states(name: str, captions: list[str], device) -> np.ndarray:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(device)
    model.eval()
    pooled = []
    for caption in captions:
        ids = tokenizer(caption, add_special_tokens=False, return_tensors="pt")["input_ids"]
        out = model.model(input_ids=ids.to(device), output_hidden_states=True, use_cache=False)
        states = out.hidden_states  # embeddings, every block; the last one is normed
        layers = [model.model.norm(s[0]) for s in states[:-1]] + [states[-1][0]]
        pooled.append(np.stack([s.float().mean(0).cpu().numpy() for s in layers]))
    return np.stack(pooled, axis=1)  # (layers, images, d)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coco1000", type=Path, default=Path(os.environ.get("VLM_COCO1000", ".")))
    parser.add_argument("--teacher", default="google/siglip2-so400m-patch16-naflex")
    parser.add_argument("--language-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--feature", choices=("mean", "pooler"), default="mean")
    parser.add_argument("--max-patches", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((args.coco1000 / "manifest.json").read_text())
    samples = manifest["samples"][: args.limit or None]
    tower = teacher_features(
        args.teacher,
        [args.coco1000 / s["image"] for s in samples],
        args.feature,
        args.max_patches,
        device,
    )
    caption = caption_states(args.language_model, [s["reference"] for s in samples], device)
    names = [f"L{index:02d}" for index in range(len(caption))]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output_dir / "geometry_features.npz",
        keys=np.asarray([str(s["key"]) for s in samples]),
        layers=np.asarray(names),
        pooled_caption=caption.astype(np.float16),
        pooled_tower=tower.astype(np.float16),
    )
    cka = [linear_cka(tower, caption[i]) for i in range(len(names))]
    best = int(np.argmax(cka))
    write_json(
        args.output_dir / "teacher_geometry.json",
        {
            "teacher": args.teacher,
            "language_model": args.language_model,
            "feature": args.feature,
            "max_patches": args.max_patches,
            "n_pairs": len(samples),
            "cka_by_caption_layer": dict(zip(names, [round(v, 5) for v in cka], strict=True)),
            "best_caption_layer": names[best],
            "mutual_knn10_best": mutual_knn(tower, caption[best]),
            "seconds": round(time.time() - start, 1),
        },
    )
    print(f"[teacher] CKA best {names[best]} {cka[best]:.4f}", flush=True)


if __name__ == "__main__":
    main()
