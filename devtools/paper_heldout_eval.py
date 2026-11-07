"""Held-out caption image-gap evaluation for paper supplement #5.

The materializer deliberately refuses to call COCO held out unless exclusion
from the *caption training corpus* is evidenced.  Karpathy split membership by
itself is not sufficient evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_reader_scalars(checkpoint: Path) -> list[dict]:
    """Read final saved scalars without the BF16 inference loader's cast."""
    from safetensors import safe_open

    config = json.loads((checkpoint / "config.json").read_text())
    log_gain = config.get("separate_image_reader_gain_parameterization", "linear") == "log"
    rows = []
    for path in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as weights:
            for name in sorted(weights.keys()):
                if name.endswith(("image_reader_head_gain", "source_balance")):
                    value = weights.get_tensor(name)
                    raw = value.float().numpy()
                    row = {"name": name, "stored_dtype": str(value.dtype), "stored": raw.tolist()}
                    if name.endswith("image_reader_head_gain"):
                        row["effective_gain"] = (np.exp(raw) if log_gain else raw).tolist()
                    rows.append(row)
    return rows


def fixed_donors(size: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(size).tolist()
    if any(i == value for i, value in enumerate(permutation)):
        permutation = permutation[1:] + permutation[:1]
    if any(i == value for i, value in enumerate(permutation)):
        raise RuntimeError("failed to construct a derangement")
    return permutation


CONDITIONS = ("correct", "shuffled", "blank")


def scored_row(
    key: str, donor_key: str, scored: list[tuple[list[int], np.ndarray]], eos_token_id: int
) -> dict:
    """One pair's per-condition NLL sums, with the final EOS target also kept apart.

    The reference ends in EOS after about 12 tokens, while training puts EOS
    after captions of about 500 words, so that one target is 18-23% of the
    token-weighted NLL and shifts the gaps unevenly across arms (audit 3,
    section 3.2). The primary metric keeps it; the caption-token fields drop it.
    A checkpoint trained without a terminal EOS gets no EOS fields.

    The content-token fields split the remaining targets once more: the last
    non-EOS target (a period in 72% of COCO-1000 references) is kept apart in
    `<condition>_last_nll`, because a recap-trained model that reads the image
    more strongly keeps predicting more description there instead of ending the
    sentence, and `<condition>_content_nll_sum` sums every target before it over
    `content_tokens` targets. So nll_sum = content_nll_sum + last_nll (+ eos_nll).
    """
    targets = scored[0][0]
    has_eos = targets[-1] == eos_token_id
    content_tokens = len(targets) - int(has_eos) - 1
    row = {"key": key, "donor_key": donor_key, "target_tokens": len(targets)}
    if content_tokens >= 0:
        row["content_tokens"] = content_tokens
    for name, (_, losses) in zip(CONDITIONS, scored, strict=True):
        row[f"{name}_nll_sum"] = float(np.sum(losses))
        if has_eos:
            row[f"{name}_eos_nll"] = float(losses[-1])
        if content_tokens >= 0:
            row[f"{name}_last_nll"] = float(losses[content_tokens])
            row[f"{name}_content_nll_sum"] = float(np.sum(losses[:content_tokens]))
    return row


def aggregate(rows: list[dict], draws: int, seed: int) -> dict:
    if len({row["key"] for row in rows}) != len(rows):
        raise ValueError("duplicate image-caption pairs")
    token_counts = np.asarray([row["target_tokens"] for row in rows], dtype=np.float64)
    values = np.asarray(
        [
            [row[f"{condition}_nll_sum"] for condition in ("correct", "shuffled", "blank")]
            for row in rows
        ],
        dtype=np.float64,
    )
    per_image = values / token_counts[:, None]
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(rows), size=(draws, len(rows)))
    sampled = per_image[indices].mean(axis=1)
    sampled_token_weighted = (
        values[indices].sum(axis=1) / token_counts[indices].sum(axis=1)[:, None]
    )
    token_nll = values.sum(axis=0) / token_counts.sum()
    result = {
        "n_pairs": len(rows),
        "n_tokens": int(token_counts.sum()),
        "conditions": ["correct", "shuffled", "blank"],
        "token_weighted_nll": token_nll.tolist(),
        "token_weighted_gaps_shuffle_blank": (token_nll[1:] - token_nll[0]).tolist(),
        "paired_image_bootstrap_token_weighted_gap_95ci": np.quantile(
            sampled_token_weighted[:, 1:] - sampled_token_weighted[:, :1],
            [0.025, 0.975],
            axis=0,
        ).T.tolist(),
        "image_weighted_nll": per_image.mean(axis=0).tolist(),
        "image_weighted_gaps_shuffle_blank": (
            per_image[:, 1:].mean(axis=0) - per_image[:, 0].mean()
        ).tolist(),
        "paired_image_bootstrap_gap_95ci": np.quantile(
            sampled[:, 1:] - sampled[:, :1], [0.025, 0.975], axis=0
        ).T.tolist(),
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
    }
    if all(f"{condition}_eos_nll" in row for row in rows for condition in CONDITIONS):
        # Additional fields; rows scored before they existed carry no EOS term.
        eos = np.asarray([[row[f"{c}_eos_nll"] for c in CONDITIONS] for row in rows])
        caption_values, caption_counts = values - eos, token_counts - 1
        caption_nll = caption_values.sum(axis=0) / caption_counts.sum()
        sampled_caption = (
            caption_values[indices].sum(axis=1) / caption_counts[indices].sum(axis=1)[:, None]
        )
        result.update(
            {
                "caption_token_weighted_nll": caption_nll.tolist(),
                "caption_token_weighted_gaps_shuffle_blank": (
                    caption_nll[1:] - caption_nll[0]
                ).tolist(),
                "paired_image_bootstrap_caption_token_gap_95ci": np.quantile(
                    sampled_caption[:, 1:] - sampled_caption[:, :1], [0.025, 0.975], axis=0
                ).T.tolist(),
                "mean_eos_nll": eos.mean(axis=0).tolist(),
            }
        )
    if all(
        f"{condition}_content_nll_sum" in row and f"{condition}_last_nll" in row
        for row in rows
        for condition in CONDITIONS
    ):
        # Additional fields on the same bootstrap draws; older rows carry no split.
        content_values = np.asarray(
            [[row[f"{c}_content_nll_sum"] for c in CONDITIONS] for row in rows]
        )
        content_counts = np.asarray([row["content_tokens"] for row in rows], dtype=np.float64)
        last = np.asarray([[row[f"{c}_last_nll"] for c in CONDITIONS] for row in rows])
        content_nll = content_values.sum(axis=0) / content_counts.sum()
        sampled_content = (
            content_values[indices].sum(axis=1) / content_counts[indices].sum(axis=1)[:, None]
        )
        result.update(
            {
                "n_content_tokens": int(content_counts.sum()),
                "content_token_weighted_nll": content_nll.tolist(),
                "content_token_weighted_gaps_shuffle_blank": (
                    content_nll[1:] - content_nll[0]
                ).tolist(),
                "paired_image_bootstrap_content_token_gap_95ci": np.quantile(
                    sampled_content[:, 1:] - sampled_content[:, :1], [0.025, 0.975], axis=0
                ).T.tolist(),
                "mean_last_nll": last.mean(axis=0).tolist(),
            }
        )
    return result


def materialize(args: argparse.Namespace) -> None:
    import pandas as pd

    frame = pd.read_parquet(args.metadata)
    frame = frame.loc[frame["split"] == args.split].sort_values("cocoid").head(args.count)
    if len(frame) < args.count:
        raise ValueError(f"only {len(frame)} records for split {args.split}")
    args.output.mkdir(parents=True, exist_ok=False)
    # WDS keys are zero-based row positions in this pinned split parquet.
    wanted = {f"{int(row.Index):09d}.jpg": row.filename for row in frame.itertuples()}
    for archive in sorted(args.wds_dir.glob("*.tar")):
        with tarfile.open(archive) as tar:
            for member in tar:
                source_name = Path(member.name).name
                if source_name in wanted:
                    target = args.output / "images" / wanted[source_name]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        raise RuntimeError(f"could not extract {member.name}")
                    target.write_bytes(extracted.read())
    train_evidence = json.loads(args.train_exclusion.read_text()) if args.train_exclusion else None
    proven = bool(train_evidence and train_evidence.get("proves_caption_train_exclusion") is True)
    donors = fixed_donors(len(frame), args.seed)
    samples = []
    for index, (_, row) in enumerate(frame.iterrows()):
        image = args.output / "images" / row["filename"]
        if not image.exists():
            raise FileNotFoundError(image)
        samples.append(
            {
                "key": str(row["cocoid"]),
                "coco_image_id": int(row["cocoid"]),
                "image": str(Path("images") / row["filename"]),
                "filename": row["filename"],
                "reference": str(row["sentences"][0]),
                "gold_texts": list(row["sentences"]),
                "split": args.split,
                "image_sha256": sha256(image),
                "donor_index": donors[index],
                "donor_key": str(frame.iloc[donors[index]]["cocoid"]),
            }
        )
    manifest = {
        "schema_version": 1,
        "dataset": "yerevann/coco-karpathy",
        "dataset_revision": args.revision,
        "metadata_file": str(args.metadata.resolve()),
        "metadata_sha256": sha256(args.metadata),
        "split": args.split,
        "selection": f"first {args.count} by numeric COCO image id",
        "permutation_seed": args.seed,
        "caption_train_exclusion_proven": proven,
        "overlap_audit": train_evidence
        or {
            "status": "UNPROVEN",
            "reason": "No caption-training membership/hash manifest supplied; COCO split disjointness does not exclude ReCap/web-data overlap.",
        },
        "samples": samples,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "pairs": len(samples),
                "heldout_proven": proven,
                "manifest": str(args.output / "manifest.json"),
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("materialize")
    make.add_argument("--metadata", type=Path, required=True)
    make.add_argument("--wds-dir", type=Path, required=True)
    make.add_argument("--output", type=Path, required=True)
    make.add_argument("--split", default="val")
    make.add_argument("--count", type=int, default=1000)
    make.add_argument("--seed", type=int, default=20261002)
    make.add_argument("--revision", required=True)
    make.add_argument("--train-exclusion", type=Path)
    make.set_defaults(func=materialize)
    summary = sub.add_parser("aggregate")
    summary.add_argument("scores", type=Path)
    summary.add_argument("--output", type=Path, required=True)
    summary.add_argument("--draws", type=int, default=10000)
    summary.add_argument("--seed", type=int, default=20261002)

    def run_summary(args: argparse.Namespace) -> None:
        payload = json.loads(args.scores.read_text())
        result = aggregate(payload["rows"], args.draws, args.seed)
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    summary.set_defaults(func=run_summary)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
