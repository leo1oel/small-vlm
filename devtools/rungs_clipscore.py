"""Rung A — CLIPScore (Hessel et al. 2021), reference-free.

CLIPScore(image, caption) = w * max(cos(E_image(image), E_text(caption)), 0),
w = 2.5 (the paper's calibration constant). Judge model: CLIP-ViT-B/16
(openai/clip-vit-base-patch16), loaded via transformers.CLIPModel — the same
architecture family used as the representation-quality anchor elsewhere in
this campaign, but here used purely as a fixed external judge, never as the
arm's own weights.

CIRCULARITY CAVEAT: distill arms (visual_distill=true) are trained to align
their own visual features toward CLIP features (student-teacher MSE/EVE
distillation). A CLIP-based judge can therefore be inflated for a distill arm
relative to a non-distill arm for reasons that have nothing to do with
caption quality -- the arm's *representations* are pulled toward CLIP's
embedding space by its training objective, independent of what its captions
actually say. Every result row stamps `clip_judge_circularity` from the
checkpoint's own `visual_distill` config field; never compare a distill arm's
CLIPScore head-to-head against a non-distill arm's without this caveat.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

CLIP_W = 2.5
CLIP_MODEL_ID = "openai/clip-vit-base-patch16"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True, help="output of rungs_generate_captions.py")
    ap.add_argument(
        "--ckpt-config", required=True, help="checkpoint dir to read visual_distill from"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    data = json.load(open(args.captions))
    query_mode = data.get("query_mode")
    if query_mode != "detailed":
        raise SystemExit(
            f"[clipscore] FATAL: {args.captions} has query_mode={query_mode!r}, but "
            f"CLIPScore must be scored on the detailed-mode generation pass. "
            f"Regenerate with --query-mode detailed (rungs_run_captions.slurm does this)."
        )
    captions_ckpt = Path(data["ckpt"]).resolve()
    config_ckpt = Path(args.ckpt_config).resolve()
    if config_ckpt != captions_ckpt:
        raise SystemExit(
            f"[clipscore] FATAL: --ckpt-config resolves to {config_ckpt}, but "
            f"{args.captions} was generated from {captions_ckpt}."
        )
    cfg = json.load(open(config_ckpt / "config.json"))
    is_distill = bool(cfg.get("visual_distill", False))

    records = data["records"]
    if not records:
        raise SystemExit(f"[clipscore] FATAL: {args.captions} contains no caption records.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[clipscore] loading {CLIP_MODEL_ID} on {device}", flush=True)
    model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)

    scores = []
    with torch.inference_mode():
        for i in range(0, len(records), args.batch_size):
            batch = records[i : i + args.batch_size]
            imgs = [Image.open(r["path"]).convert("RGB") for r in batch]
            caps = [r["generated_caption"] or "" for r in batch]

            img_inputs = processor(images=imgs, return_tensors="pt").to(device)
            txt_inputs = processor(
                text=caps, return_tensors="pt", padding=True, truncation=True, max_length=77
            ).to(device)

            # transformers 5.x: get_image_features/get_text_features return
            # BaseModelOutputWithPooling (not a raw tensor); pooler_output is
            # the CLIP joint-embedding-space projection (512-dim for B/16).
            img_emb = model.get_image_features(**img_inputs).pooler_output
            txt_emb = model.get_text_features(**txt_inputs).pooler_output
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
            cos = (img_emb * txt_emb).sum(dim=-1)
            batch_scores = (CLIP_W * cos.clamp(min=0)).tolist()
            scores.extend(batch_scores)
            if (i // args.batch_size) % 5 == 0:
                print(f"[clipscore] {i + len(batch)}/{len(records)}", flush=True)

    mean_score = sum(scores) / len(scores)
    out = {
        "arm": data["arm"],
        "ckpt": data["ckpt"],
        "n": len(scores),
        "clip_judge_model": CLIP_MODEL_ID,
        "clip_judge_weight": CLIP_W,
        "visual_distill": is_distill,
        "clip_judge_circularity": is_distill,
        "clipscore_mean": mean_score,
        "clipscore_per_image": scores,
        "captions_source": args.captions,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"))
    print(
        f"[clipscore] arm={data['arm']} n={len(scores)} mean={mean_score:.4f} "
        f"circularity={is_distill}",
        flush=True,
    )


if __name__ == "__main__":
    main()
