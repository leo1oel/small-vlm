"""Turn the four arms' outputs into the contrasts this experiment asks for.

Every contrast is the same arm with the cut minus that arm intact, paired on the repo's
committed machinery (devtools/eval_stats.py): CAPEval on the two-level bootstrap that
resamples the 300 images and then draws one judge pass per image per arm, ReCap-256 and
COCO-1000 on the paired image bootstrap. Nothing is rescored here -- the COCO-1000
content-token rows are E1's own, read from its sweep directory, so this experiment's
COCO column is the one E1 published rather than a second measurement of it.

  uv run --no-sync python experiments/2026-11-16-native-mask-generation/readout.py \
    --run <run dir> --e1-sweep <E1 sweep dir> --output-dir <results dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import eval_stats
from eval_stats import (
    DRAWS,
    _align,
    _find,
    capeval_summary,
    coco1000_rows,
    load_judge_passes,
    paired_ratio_difference,
    recap_summary,
)

ARMS = ("n-dist", "p")
LABELS = {"intact": "intact", "p14": "prefix(14)"}
# The committed margins this experiment judges against.
MARGIN = {"capeval_pp": 2.0, "recap_nll": 0.003}


def coco_contrast(sweep: Path, arm: str, draws: int) -> dict[str, Any]:
    """E1's own COCO-1000 rows, paired: prefix(14) minus intact, content-token NLL."""
    files = {
        label: _find(sweep / arm / directory, "coco1000.json")
        for label, directory in (("intact", "intact"), ("p14", "p14"))
    }
    if any(path is None for path in files.values()):
        raise SystemExit(f"E1's COCO rows for {arm} are not under {sweep}")
    rows = {label: coco1000_rows(path) for label, path in files.items()}
    a, b = rows["intact"], rows["p14"]
    ia, ib = _align(a["keys"], b["keys"])
    out = {
        "source": {label: str(path) for label, path in files.items()},
        "n_images": int(len(ia)),
    }
    for prefix, nll_key, tok_key in (
        ("content_token", "content_nll", "content_tokens"),
        ("caption_token", "caption_nll", "caption_tokens"),
    ):
        if nll_key not in a or nll_key not in b:
            continue
        out[prefix] = {
            "intact": float(a[nll_key][ia][:, 0].sum() / a[tok_key][ia].sum()),
            "p14": float(b[nll_key][ib][:, 0].sum() / b[tok_key][ib].sum()),
            "difference": paired_ratio_difference(
                a[nll_key][ia][:, 0], a[tok_key][ia], b[nll_key][ib][:, 0], b[tok_key][ib], draws
            ),
        }
    return out


def arm_summary(directory: Path) -> dict[str, Any]:
    """One arm's own numbers: CAPEval over its passes, ReCap-256, caption shape."""
    out: dict[str, Any] = {"dir": str(directory)}
    judge = directory / "judge"
    if judge.is_dir():
        out["capeval"] = capeval_summary(load_judge_passes(judge))
    recap = _find(directory, "recap256.jsonl")
    if recap is not None:
        out["recap256"] = recap_summary(recap)
    stats = directory / "capeval-caption-stats.json"
    if stats.is_file():
        out["caption_stats"] = json.loads(stats.read_text())
    return out


def resolved(entry: dict[str, Any], margin: float, higher_is_better: bool) -> str:
    """How the committed margin reads this contrast, with the direction named.

    The margin only says whether the move is large enough to report; which way it went
    is the metric's own convention, so both go in the sentence.
    """
    low, high = entry["ci95"]
    if not (low > 0 or high < 0):
        return "unresolved (the interval covers zero)"
    improved = (entry["difference"] > 0) == higher_is_better
    way = "better" if improved else "worse"
    if abs(entry["difference"]) >= margin:
        return f"{way} by more than the margin"
    return f"{way}, but inside the margin"


def fmt(entry: dict[str, Any], digits: int = 2, sign: bool = True) -> str:
    low, high = entry["ci95"]
    mark = "+" if sign and entry["difference"] >= 0 else ""
    return f"{mark}{entry['difference']:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def render(result: dict[str, Any]) -> str:
    lines = [
        "# Native with the early read cut: does generation get better?",
        "",
        "Every row is **prefix(14) minus intact on the same arm**, paired "
        f"({result['draws']:,} bootstrap draws). CAPEval is in percentage points, the "
        "NLLs in nats per token. The committed margins are "
        f"{MARGIN['capeval_pp']:.1f} pp on CAPEval and {MARGIN['recap_nll']:.3f} on "
        "ReCap NLL.",
        "",
        "## The contrast that answers the question",
        "",
        "| Arm | CAPEval coverage C | CAPEval precision P | ReCap-256 NLL | COCO-1000 content NLL |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        contrast = result["contrasts"][arm]
        capeval = contrast.get("capeval") or {}
        recap = (contrast.get("recap256") or {}).get("nll_image")
        coco = (contrast.get("coco1000") or {}).get("content_token", {}).get("difference")
        cells = [
            fmt(capeval["C"]) if "C" in capeval else "-",
            fmt(capeval["P"]) if "P" in capeval else "-",
            fmt(recap, 4) if recap else "-",
            fmt(coco, 4) if coco else "-",
        ]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Lower is better for both NLLs; higher is better for coverage and precision.",
        "",
        "## Each arm's own numbers",
        "",
        "| Arm | Cut | C | P | ReCap NLL | mean caption words | at the 2048 cap | looping |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for label in ("intact", "p14"):
            summary = result["arms"][arm][label]
            capeval = summary.get("capeval", {})
            recap = summary.get("recap256", {})
            stats = summary.get("caption_stats", {})
            lines.append(
                f"| {arm} | {LABELS[label]} | "
                f"{capeval.get('C', {}).get('mean_over_passes', float('nan')):.2f} | "
                f"{capeval.get('P', {}).get('mean_over_passes', float('nan')):.2f} | "
                f"{recap.get('nll_image', {}).get('value', float('nan')):.4f} | "
                f"{stats.get('mean_words', float('nan')):.0f} | "
                f"{stats.get('at_cap', '-')} | {stats.get('looping', '-')} |"
            )
    lines += ["", "## Verdicts against the committed margins", ""]
    for arm in ARMS:
        contrast = result["contrasts"][arm]
        capeval = contrast.get("capeval") or {}
        recap = (contrast.get("recap256") or {}).get("nll_image")
        for field, margin in (("C", MARGIN["capeval_pp"]), ("P", MARGIN["capeval_pp"])):
            if field in capeval:
                verdict = resolved(capeval[field], margin, higher_is_better=True)
                lines.append(f"- {arm} CAPEval {field}: {verdict}")
        if recap:
            verdict = resolved(recap, MARGIN["recap_nll"], higher_is_better=False)
            lines.append(f"- {arm} ReCap NLL: {verdict}")
        # E1's own number, on the same scale, so the two caption distributions can be
        # read against each other rather than one at a time.
        coco = (contrast.get("coco1000") or {}).get("content_token", {}).get("difference")
        if coco:
            verdict = resolved(coco, MARGIN["recap_nll"], higher_is_better=False)
            lines.append(f"- {arm} COCO-1000 content NLL (E1's rows): {verdict}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--e1-sweep", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()

    result: dict[str, Any] = {
        "run": str(args.run),
        "e1_sweep": str(args.e1_sweep),
        "draws": args.draws,
        "margins": MARGIN,
        "arms": {},
        "contrasts": {},
    }
    for arm in ARMS:
        result["arms"][arm] = {
            label: arm_summary(args.run / arm / label) for label in ("intact", "p14")
        }
        contrast = eval_stats.compare(args.run / arm / "intact", args.run / arm / "p14", args.draws)
        contrast["coco1000"] = coco_contrast(args.e1_sweep, arm, args.draws)
        result["contrasts"][arm] = contrast

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "readout.json").write_text(json.dumps(result, indent=2) + "\n")
    text = render(result)
    (args.output_dir / "readout.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
