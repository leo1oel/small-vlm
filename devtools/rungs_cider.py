"""Rung A — COCO Karpathy-test CIDEr, scored from an already-generated
captions jsonl (rungs_generate_captions.py's output, --query-mode concise --
see that script's module docstring for why CIDEr needs the concise pass and
not the detailed one CLIPScore uses). Standard scorer:
pycocoevalcap's Cider (Vedantam et al. 2015 CIDEr-D), TF-IDF fit on the
5 references per image within THIS run's own subsample (the standard
per-corpus TF-IDF convention pycocoevalcap uses -- not fit against the full
5000-image Karpathy test corpus when a gate subsample is scored, which is
the honest reading: a gate CIDEr number is not bit-comparable to the
full-5k endpoint CIDEr number for this reason, and this script flags
`subsampled`/`n` on every result so the two are never silently conflated).
"""

import argparse
import json
from pathlib import Path

from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--captions",
        required=True,
        help="output of rungs_generate_captions.py (--query-mode concise)",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = json.load(open(args.captions))
    query_mode = data.get("query_mode")
    if query_mode != "concise":
        raise SystemExit(
            f"[cider] FATAL: {args.captions} has query_mode={query_mode!r}, but "
            f"CIDEr must be scored on the concise-mode generation pass: detailed "
            f"~54-word captions collapse CIDEr's per-n-gram TF-IDF score to ~0 "
            f"against COCO's ~10-word references regardless of caption quality "
            f"(see rungs_generate_captions.py's module docstring). Regenerate "
            f"with --query-mode concise (rungs_run_cider.slurm does this)."
        )
    records = data["records"]

    gts = {}
    res = {}
    for i, r in enumerate(records):
        key = str(r["coco_id"])
        gts[key] = [{"caption": c} for c in r["refs"]]
        res[key] = [{"caption": r["generated_caption"] or ""}]

    tokenizer = PTBTokenizer()
    gts_tok = tokenizer.tokenize(gts)
    res_tok = tokenizer.tokenize(res)

    cider_scorer = Cider()
    mean_score, per_image_scores = cider_scorer.compute_score(gts_tok, res_tok)

    keys = list(gts_tok.keys())
    out = {
        "arm": data["arm"],
        "ckpt": data["ckpt"],
        "n": len(records),
        "subsampled": len(records) < 5000,
        "full_karpathy_test_n": 5000,
        "scorer": "pycocoevalcap.cider.Cider (CIDEr-D), PTBTokenizer",
        "cider_mean": float(mean_score),
        "cider_per_image": {k: float(s) for k, s in zip(keys, per_image_scores, strict=True)},
        "captions_source": args.captions,
        "query_mode": query_mode,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"))
    print(
        f"[cider] arm={data['arm']} n={len(records)} subsampled={out['subsampled']} "
        f"CIDEr={mean_score:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
