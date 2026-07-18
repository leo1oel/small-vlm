"""Shared Rung-A generation pass: greedy captions on the COCO Karpathy-test
subsample via the model's own generative pathway. Produces the captions jsonl
(image id, generated caption, refs) that BOTH `rungs_clipscore.py` (via
`rungs_run_captions.slurm`) and `rungs_cider.py` (via `rungs_run_cider.slurm`)
score independently -- this script only generates, it never scores.

TWO query modes, because they serve genuinely different purposes and one
prompt cannot serve both honestly:

  --query-mode detailed (default): "<image>" for the plain (S1) template,
    "<image>\\nDescribe this image in detail." for chat (S2/SFT) templates --
    this repo's own established caption-eval convention
    (parallel_decode.py / encabl_eval.py), matching the style of the manual
    /12 caption-rubric spot-checks. Used for CLIPScore, which is
    length-robust (cosine similarity of pooled embeddings).

  --query-mode concise: "<image>" for plain (unchanged -- S1 pretraining
    already elicits COCO-length captions with no extra instruction), but
    "<image>\\nProvide a one-sentence caption for this image." for chat
    templates. Grounded design change vs the brief's single-prompt-per-arm
    assumption (found empirically, not planned): the "detailed" S2 prompt
    elicits ~54-word captions against COCO's ~10-word references, and CIDEr's
    per-n-gram (1..4) TF-IDF cosine similarity collapses under that length
    mismatch to ~1e-8 even for genuinely on-topic captions -- confirmed by a
    sanity check (exact-match candidate scores 5.9, a moderately verbose
    but length-matched candidate scores 1.1, the real 54-word candidates
    score ~1e-8) -- a well-documented property of CIDEr, not a scorer bug.
    CIDEr is only ever scored off the concise-mode generation.

Runtime dependency (`cross_modal_mask_mode=bidir_image`): checkpoints in the
stdmse lineage (and any future arm trained with this mode) serialize
`cross_modal_mask_mode="bidir_image"` in their `config.json`. That mode's
implementation ships to `main` separately in PR #37
(`src/vlm/models/xmodal_mask.py::build_cross_modal_mask`,
`src/vlm/models/modeling_vlm.py::install_xmodal_masks`) -- this script has no
special-casing of its own for it, it relies entirely on `generate_response`/
`load_model` (`vlm.inference.eval`) picking up the mode from the checkpoint's
own config and applying it transparently. Running these scorers against a
`main` checkout that predates PR #37 will either raise
(`ValueError: unknown cross_modal_mask mode`) on `generate()`, or -- more
dangerously -- silently fall back to plain causal attention for a bare
`forward(labels=None)` call, scoring the checkpoint under attention it was
never trained/evaluated with. No action needed once PR #37 is on `main`;
flagged here so a future arm/checkpoint that introduces a NEW
`cross_modal_mask_mode` value doesn't hit this class of gap silently again.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from vlm.inference.eval import generate_response, load_model


def build_query(conversation_version: str, mode: str) -> str:
    if conversation_version == "plain":
        return "<image>"
    if mode == "concise":
        return "<image>\nProvide a one-sentence caption for this image."
    return "<image>\nDescribe this image in detail."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-captions", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--query-mode", choices=["detailed", "concise"], default="detailed")
    ap.add_argument("--limit", type=int, default=0, help="0 = full manifest subsample")
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    images = manifest["images"]
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f"[caption-gen] FATAL: {args.manifest} contains no images to caption.")

    print(f"[caption-gen] loading {args.ckpt}", flush=True)
    model, processor, info = load_model(args.ckpt, bf16=True, attn_implementation="sdpa")
    conv = info["conversation_version"]
    query = build_query(conv, args.query_mode)
    print(
        f"[caption-gen] arm={args.arm} conv={conv} query={query!r} n={len(images)} "
        f"encoder_free={info['encoder_free']}",
        flush=True,
    )

    records = []
    t0 = time.time()
    for i, item in enumerate(images):
        img = Image.open(item["path"]).convert("RGB")
        with torch.inference_mode():
            cap = generate_response(
                model,
                processor,
                query=query,
                images=img,
                temperature=0.0,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
            )
        records.append(
            {
                "coco_id": item["coco_id"],
                "path": item["path"],
                "generated_caption": cap,
                "refs": item["refs"],
            }
        )
        if (i + 1) % 25 == 0 or (i + 1) == len(images):
            dt = time.time() - t0
            print(
                f"[caption-gen] {i + 1}/{len(images)}  ({dt:.0f}s, {dt / (i + 1):.2f}s/img)",
                flush=True,
            )

    out = {
        "arm": args.arm,
        "ckpt": args.ckpt,
        "conversation_version": conv,
        "query_template": query,
        "query_mode": args.query_mode,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "n": len(records),
        "manifest_source": args.manifest,
        "records": records,
    }
    Path(args.out_captions).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out_captions, "w"))
    print(f"[caption-gen] wrote {args.out_captions} (n={len(records)})", flush=True)


if __name__ == "__main__":
    main()
