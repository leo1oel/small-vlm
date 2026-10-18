"""N6: per-token image gain of an encoder teacher and the native model's per-token deficit.

`score` runs one model over a caption set (manifest of image + reference, as
materialize_caption_eval_set.py writes) and stores every caption target's NLL under the
correct image and, with --shuffled, under the next sample's image resized to this one's
size (read_shock_score.py's donor), in fp32 like tier A's image-use scorer. `--shard i/n`
scores every n-th sample from i, so a large set splits into parallel jobs.

`summarize` joins a teacher's and a native model's shards on the sample keys and the
target ids they share (a newline-terminal checkpoint's last target merges the terminal
into the caption's last token, so each caption's final target is left out of both), and
reports, with a bootstrap over samples:

  gain     = log p_teacher(token | correct image) - log p_teacher(token | shuffled image)
  deficit  = log p_teacher(token | correct image) - log p_native(token | correct image)
  share    = the native model's positive deficit (summed over the tokens it predicts worse
             than the teacher) carried by the top 20% of tokens by teacher gain, over all
             of it (the gain threshold is the full set's 80th percentile); the signed share
             of the total deficit beside it, meaningful only when that total is positive

plus the deficit and gain per gain quintile.

  python devtools/token_image_gain.py score --checkpoint <ckpt> --eval-dir <set> \\
      --output <dir>/shard-0.npz [--shuffled] [--shard 0/8] [--limit N]
  python devtools/token_image_gain.py summarize --teacher '<dir>/shard-*.npz' \\
      --native '<dir>/shard-*.npz' --output summary.json
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

TOP_SHARE = 0.2
DRAWS = 10_000
SEED = 20261014


def token_nll(model: Any, ids: list[int], media: dict, image_token_index: int):
    """NLL of every caption target (the first predicted by the last image row)."""
    import torch
    import torch.nn.functional as F

    tokens = [image_token_index, *ids]
    input_ids = torch.tensor([tokens], device=model.device)
    with torch.inference_mode():
        logits = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
            return_dict=True,
            **media,
        ).logits[0]
    count = len(ids)
    predicted = logits[-count - 1 : -1].float()
    targets = torch.tensor(ids, device=model.device)
    return F.cross_entropy(predicted, targets, reduction="none").cpu().numpy()


def score(args: argparse.Namespace) -> None:
    from PIL import Image
    from read_shock_score import caption_ids

    from vlm.inference.eval import (
        _data_args_from_config,
        load_model,
        prepare_media_inputs,
        resolve_conv_mode,
    )
    from vlm.utils import conversation as conversation_lib

    samples = json.loads((args.eval_dir / "manifest.json").read_text())["samples"]
    samples = samples[: args.limit or None]
    index, _, count = args.shard.partition("/")
    mine = list(range(int(index), len(samples), int(count)))
    model, processor, _ = load_model(str(args.checkpoint), bf16=False)
    model.eval()
    mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if mode != "plain":
        raise ValueError(f"expected a plain caption checkpoint, got {mode}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
    data_args = _data_args_from_config(model.config)
    keys, offsets, ids_all, right, shuffled = [], [0], [], [], []
    start = time.time()
    for done, position in enumerate(mine):
        sample = samples[position]
        ids = caption_ids(processor, data_args, sample["reference"], args.max_caption_tokens)
        with Image.open(args.eval_dir / sample["image"]) as handle:
            image = handle.convert("RGB")
        media = prepare_media_inputs(model, processor, [image], [], data_args)
        right.append(token_nll(model, ids, media, data_args.image_token_index))
        if args.shuffled:
            donor = samples[(position + 1) % len(samples)]
            with Image.open(args.eval_dir / donor["image"]) as handle:
                picture = handle.convert("RGB").resize(image.size, Image.Resampling.BICUBIC)
            media = prepare_media_inputs(model, processor, [picture], [], data_args)
            shuffled.append(token_nll(model, ids, media, data_args.image_token_index))
        keys.append(str(sample["key"]))
        ids_all.extend(ids)
        offsets.append(len(ids_all))
        if (done + 1) % 200 == 0 or done + 1 == len(mine):
            print(f"[gain] {done + 1}/{len(mine)} ({time.time() - start:.0f}s)", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "keys": np.asarray(keys),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "ids": np.asarray(ids_all, dtype=np.int32),
        "nll_right": np.concatenate(right).astype(np.float32),
        "checkpoint": np.asarray(str(args.checkpoint.resolve())),
    }
    if shuffled:
        arrays["nll_shuffled"] = np.concatenate(shuffled).astype(np.float32)
    temporary = args.output.with_name(args.output.name + ".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(args.output)


def load_shards(pattern: str) -> dict[str, dict[str, np.ndarray]]:
    """key -> {ids, nll_right[, nll_shuffled]} over every shard matching `pattern`."""
    out: dict[str, dict[str, np.ndarray]] = {}
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no shards match {pattern}")
    for path in paths:
        with np.load(path) as data:
            offsets = data["offsets"]
            fields = [f for f in ("nll_right", "nll_shuffled") if f in data.files]
            values = {f: data[f] for f in fields}
            for row, key in enumerate(data["keys"]):
                span = slice(offsets[row], offsets[row + 1])
                out[str(key)] = {
                    "ids": data["ids"][span],
                    **{f: v[span] for f, v in values.items()},
                }
    return out


def aligned(
    teacher: dict[str, dict[str, np.ndarray]], native: dict[str, dict[str, np.ndarray]]
) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    """Per shared sample: (gain, deficit) over the targets both models share, the
    caption's final target left out."""
    keys, gains, deficits = [], [], []
    for key in sorted(set(teacher) & set(native)):
        t, n = teacher[key], native[key]
        length = min(len(t["ids"]), len(n["ids"])) - 1
        same = np.flatnonzero(t["ids"][:length] != n["ids"][:length])
        length = int(same[0]) if len(same) else length
        if length <= 0:
            continue
        keys.append(key)
        gains.append(t["nll_shuffled"][:length] - t["nll_right"][:length])
        deficits.append(n["nll_right"][:length] - t["nll_right"][:length])
    return keys, gains, deficits


def summarize_gain(gains: list[np.ndarray], deficits: list[np.ndarray], draws: int, seed: int):
    from geometry_stats import draw_counts, interval

    flat_gain = np.concatenate(gains)
    threshold = float(np.quantile(flat_gain, 1 - TOP_SHARE))
    edges = np.quantile(flat_gain, [0.2, 0.4, 0.6, 0.8])
    per_sample = []
    for gain, deficit in zip(gains, deficits, strict=True):
        top = gain >= threshold
        quintile = np.searchsorted(edges, gain, side="right")
        worse = np.maximum(deficit, 0.0)
        row = [deficit.sum(), deficit[top].sum(), len(gain), top.sum(), gain.sum()]
        row += [worse.sum(), worse[top].sum()]
        for q in range(5):
            chosen = quintile == q
            row += [deficit[chosen].sum(), gain[chosen].sum(), chosen.sum()]
        per_sample.append(row)
    table = np.asarray(per_sample, dtype=np.float64)
    counts = draw_counts(len(table), draws, seed)
    sums = counts @ table  # draws x columns
    out: dict[str, Any] = {
        "n_samples": len(table),
        "n_tokens": int(table[:, 2].sum()),
        "gain_threshold_top20": threshold,
        "gain_quintile_edges": edges.tolist(),
        # The native model can be better than the teacher on most tokens (a stronger caption
        # prior), so the signed total can be near zero or negative; the share of the
        # positive deficit, the tokens it predicts worse, stays defined (null: 20%).
        "share_of_positive_deficit_in_top20": interval(sums[:, 6] / sums[:, 5]),
        "share_of_deficit_in_top20": interval(sums[:, 1] / sums[:, 0]),
        "mean_positive_deficit": interval(sums[:, 5] / sums[:, 2]),
        "top20_token_share": interval(sums[:, 3] / sums[:, 2]),
        "mean_deficit": interval(sums[:, 0] / sums[:, 2]),
        "mean_gain": interval(sums[:, 4] / sums[:, 2]),
        "quintiles": [],
    }
    for q in range(5):
        column = 7 + 3 * q
        out["quintiles"].append(
            {
                "quintile": q + 1,
                "deficit_share": interval(sums[:, column] / sums[:, 0]),
                "mean_deficit": interval(sums[:, column] / sums[:, column + 2]),
                "mean_gain": interval(sums[:, column + 1] / sums[:, column + 2]),
            }
        )
    return out


def summarize(args: argparse.Namespace) -> None:
    teacher, native = load_shards(args.teacher), load_shards(args.native)
    if not all("nll_shuffled" in v for v in teacher.values()):
        raise SystemExit("the teacher shards need --shuffled scores")
    keys, gains, deficits = aligned(teacher, native)
    result = summarize_gain(gains, deficits, args.draws, args.seed)
    result.update(
        {
            "teacher": args.teacher,
            "native": args.native,
            "teacher_samples": len(teacher),
            "native_samples": len(native),
            "draws": args.draws,
            "seed": args.seed,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    share = result["share_of_positive_deficit_in_top20"]
    print(f"[gain] {len(keys)} samples: top-20% share {share['value']:.3f} {share['ci95']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("score")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--shuffled", action="store_true")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-caption-tokens", type=int, default=0)
    p = sub.add_parser("summarize")
    p.add_argument("--teacher", required=True, help="glob of the teacher's shards")
    p.add_argument("--native", required=True, help="glob of the native model's shards")
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    score(args) if args.command == "score" else summarize(args)


if __name__ == "__main__":
    main()
