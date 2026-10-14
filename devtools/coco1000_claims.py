"""Re-derive COCO-1000 claims with and without the EOS target, from per-sample scores.

The production COCO-1000 NLL counts the EOS target after each short reference,
which is 18-23% of the token-weighted NLL and moves unevenly with the image
condition (audit 3, section 3.2); the captain made the caption-token NLL primary.
This script reads per-sample files that keep the EOS term apart, either
`paper_heldout_score.py` output (rows with `<condition>_eos_nll`) or the audit's
`eos_decomp.py` output (rows with `sum` and `eos` lists), and reports every arm and
every claim under both metrics with the campaign's paired image bootstrap
(`eval_stats.py`):

    uv run --no-sync python devtools/coco1000_claims.py claims.json out_dir [--scores-dir DIR]

`claims.json` names the arms (`{"arms": {name: {"path": ..., "label": ...}}}`, paths
relative to `--scores-dir`, default the config's directory) and the claims
(`{"claims": [{"id", "draft", "a", "b", "metric", "draft_sign"}]}`). A claim is about
`b - a` of one metric: `correct` (NLL with the correct image), `shuffle_gap` or
`blank_gap`; `draft_sign` is the sign the draft asserts. A claim holds when the
caption-token paired CI excludes zero with the draft's sign, is reversed when it
excludes zero with the opposite sign, and is unsupported when it covers zero; a
`draft_sign` of 0 (the draft asserts no difference) holds when the CI covers zero
and otherwise differs. A checkpoint trained without a terminal EOS has no EOS
term, so its caption-token values equal its all-token values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from eval_stats import paired_ratio_difference, ratio_bootstrap

CONDITIONS = ("correct", "shuffled", "blank")
METRICS = ("correct", "shuffle_gap", "blank_gap")
VARIANTS = ("with_eos", "caption_tokens")


def load_rows(path: Path) -> dict:
    """Key-sorted token counts, condition NLL sums and EOS NLLs (zero without an EOS target)."""
    data = json.loads(path.read_text())
    keys, counts, sums, eos = [], [], [], []
    has_eos = True
    for row in data["rows"]:
        keys.append(str(row["key"]))
        if "sum" in row:  # eos_decomp.py: every row ends in EOS by construction
            counts.append(row["n"])
            sums.append(row["sum"])
            eos.append(row["eos"])
            continue
        counts.append(row["target_tokens"])
        sums.append([row[f"{c}_nll_sum"] for c in CONDITIONS])
        if all(f"{c}_eos_nll" in row for c in CONDITIONS):
            eos.append([row[f"{c}_eos_nll"] for c in CONDITIONS])
        else:
            has_eos = False
            eos.append([0.0, 0.0, 0.0])
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: duplicate keys")
    order = np.argsort(keys)
    n = np.asarray(counts, dtype=np.float64)[order]
    total = np.asarray(sums, dtype=np.float64)[order]
    eos_nll = np.asarray(eos, dtype=np.float64)[order]
    return {
        "keys": [keys[i] for i in order],
        "has_eos": has_eos,
        "eos": eos_nll,
        "total": total,
        "checkpoint": data.get("checkpoint"),
        "with_eos": (total, n),
        "caption_tokens": (total - eos_nll, n - 1 if has_eos else n),
    }


def metric_numerators(sums: np.ndarray) -> np.ndarray:
    """Per-image numerators of (correct NLL, shuffle gap, blank gap) over token counts."""
    return np.stack([sums[:, 0], sums[:, 1] - sums[:, 0], sums[:, 2] - sums[:, 0]], axis=1)


def summarize(config: dict, base: Path) -> dict:
    # Relative paths resolve against `base`; absolute ones stay as they are.
    arms = {name: load_rows(base / spec["path"]) for name, spec in config["arms"].items()}
    keys = next(iter(arms.values()))["keys"]
    for name, arm in arms.items():
        if arm["keys"] != keys:
            raise ValueError(f"arm {name} scored a different image set")
    arm_rows = {}
    for name, arm in arms.items():
        row = {
            "label": config["arms"][name].get("label", name),
            "checkpoint": arm["checkpoint"],
            "has_eos": arm["has_eos"],
            "eos_share": (arm["eos"].sum(axis=0) / arm["total"].sum(axis=0)).tolist(),
            "mean_eos_nll": arm["eos"].mean(axis=0).tolist(),
        }
        for variant in VARIANTS:
            sums, counts = arm[variant]
            values = ratio_bootstrap(metric_numerators(sums), counts)
            row[variant] = {
                metric: {
                    "value": values["value"][i],
                    "ci95": [values["ci95"][0][i], values["ci95"][1][i]],
                }
                for i, metric in enumerate(METRICS)
            } | {"nll": (sums.sum(axis=0) / counts.sum()).tolist()}
        arm_rows[name] = row
    claims = []
    for claim in config["claims"]:
        metric = METRICS.index(claim["metric"])
        row = dict(claim)
        for variant in VARIANTS:
            (sums_a, counts_a) = arms[claim["a"]][variant]
            (sums_b, counts_b) = arms[claim["b"]][variant]
            row[variant] = paired_ratio_difference(
                metric_numerators(sums_a)[:, metric],
                counts_a,
                metric_numerators(sums_b)[:, metric],
                counts_b,
            )
        low, high = row["caption_tokens"]["ci95"]
        sign = 1 if low > 0 else -1 if high < 0 else 0
        if claim["draft_sign"] == 0:
            row["status"] = "holds" if sign == 0 else "differs"
        elif sign == 0:
            row["status"] = "unsupported"
        else:
            row["status"] = "holds" if sign == claim["draft_sign"] else "reversed"
        claims.append(row)
    return {
        "n_pairs": len(keys),
        "bootstrap": "paired image-level, eval_stats.py defaults (10,000 draws)",
        "arms": arm_rows,
        "claims": claims,
    }


def interval(values: list[float]) -> str:
    return f"[{values[0]:+.3f}, {values[1]:+.3f}]"


def markdown(summary: dict) -> str:
    lines = [
        "# COCO-1000 claims on caption tokens",
        "",
        f"{summary['n_pairs']} image-reference pairs; {summary['bootstrap']} bootstrap.",
        "Gaps are shuffled or blank NLL minus correct NLL (nats per token); "
        "a claim is about b - a.",
        "",
        "## Claims",
        "",
        "| Claim | Draft | Metric | b - a | With EOS | Caption tokens | Status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for claim in summary["claims"]:
        cells = [f"{claim[v]['difference']:+.3f} {interval(claim[v]['ci95'])}" for v in VARIANTS]
        lines.append(
            f"| {claim['id']} | {claim['draft']} | {claim['metric']} | "
            f"{claim['b']} - {claim['a']} | {cells[0]} | {cells[1]} | {claim['status']} |"
        )
    lines += [
        "",
        "## Arms",
        "",
        "| Arm | NLL c/s/b, with EOS | NLL c/s/b, caption tokens | Shuffle gap, caption tokens "
        "| Blank gap, caption tokens | Shuffle gap, with EOS | Blank gap, with EOS "
        "| EOS share (correct) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, arm in summary["arms"].items():
        nll = ["/".join(f"{x:.3f}" for x in arm[v]["nll"]) for v in VARIANTS]
        gaps = [
            f"{arm[v][m]['value']:+.3f} {interval(arm[v][m]['ci95'])}"
            for v in ("caption_tokens", "with_eos")
            for m in ("shuffle_gap", "blank_gap")
        ]
        share = f"{arm['eos_share'][0]:.3f}" if arm["has_eos"] else "no EOS target"
        lines.append(
            f"| {name}: {arm['label']} | {nll[0]} | {nll[1]} | "
            + " | ".join(gaps)
            + f" | {share} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--scores-dir",
        type=Path,
        help="base of relative arm paths (default: the config's directory)",
    )
    args = parser.parse_args()
    summary = summarize(json.loads(args.config.read_text()), args.scores_dir or args.config.parent)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "claims.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output_dir / "claims.md").write_text(markdown(summary))
    print(markdown(summary))


if __name__ == "__main__":
    main()
