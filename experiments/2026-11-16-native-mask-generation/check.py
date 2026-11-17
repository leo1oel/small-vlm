"""Read the preflight's outputs and write one verdict file per arm (login node, seconds).

It folds preflight.py's generation checks together with the off-path check on the
scoring half: an uncut ReCap-256 run must reproduce the committed rows of this
checkpoint. "Reproduce" is per sample and in nats per token, not bit for bit -- N-dist's
committed rows were scored on the seed cluster, on other hardware -- so the verdict is
the largest per-sample difference against a tolerance, and the file records it.

  uv run --no-sync python experiments/2026-11-16-native-mask-generation/check.py \
    <preflight dir> <arm> <repo> [--output-dir experiments/.../results/preflight]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# Committed ReCap-256 rows of each arm's checkpoint, at the same conditions.
REFERENCE = {
    "n-dist": (
        "experiments/2026-10-24-route-selfdistill/results/n-dist-s42/recap256.jsonl",
        "scored on the seed cluster, so it agrees to hardware tolerance, not bit for bit",
    ),
    "p": (
        "experiments/2026-11-10-sma65-tillicum-readout/results/n-twopass-s42-twopass/"
        "recap256.jsonl",
        "scored on Tillicum by the same launcher",
    ),
}
TOLERANCE = 0.002  # nats per token


def rows(path: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["key"]] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preflight", type=Path)
    parser.add_argument("arm", choices=tuple(REFERENCE))
    parser.add_argument("repo", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = parser.parse_args()

    directory = args.preflight / args.arm
    verdict: dict[str, Any] = json.loads((directory / "generation.json").read_text())
    reference_path, caveat = REFERENCE[args.arm]
    mine = rows(directory / "recap256-uncut.jsonl")
    committed = rows(args.repo / reference_path)
    shared = sorted(set(mine) & set(committed))
    if not shared:
        raise SystemExit("the uncut ReCap-256 run shares no sample with the committed rows")
    # The shuffled condition borrows the NEXT manifest sample's image, so a short run
    # wraps its last sample's donor back to the first instead of to the sample after it.
    # Compare only the rows whose donor is the one the committed run used.
    donor_mismatch = [
        key for key in shared if mine[key]["donor_key"] != committed[key]["donor_key"]
    ]
    shared = [key for key in shared if key not in set(donor_mismatch)]
    if not shared:
        raise SystemExit("every shared ReCap-256 sample had a different shuffled donor")
    differences = {}
    for condition in ("image", "shuffled"):
        worst = 0.0
        for key in shared:
            tokens = mine[key]["target_tokens"]
            if tokens != committed[key]["target_tokens"]:
                raise SystemExit(f"{key}: target token counts differ from the committed row")
            worst = max(worst, abs(mine[key][condition] - committed[key][condition]) / tokens)
        differences[condition] = worst
    verdict["recap_off_path"] = {
        "reference": reference_path,
        "caveat": caveat,
        "samples": len(shared),
        "skipped_for_a_different_shuffled_donor": sorted(donor_mismatch),
        "max_nats_per_token": differences,
        "tolerance": args.tolerance,
        "agrees": all(value <= args.tolerance for value in differences.values()),
    }
    # The entry points launch.sh calls, not the library they call: a cut armed inside
    # the library and disarmed before the script used it cost this experiment a run.
    captions = {
        name: json.loads((directory / f"script-{name}" / "capeval-captions.json").read_text())
        for name in ("uncut", "cut")
    }
    cut_rows = rows(directory / "recap256-cut.jsonl")
    moved = {
        key: abs(cut_rows[key]["image"] - mine[key]["image"]) / mine[key]["target_tokens"]
        for key in sorted(set(cut_rows) & set(mine))
    }
    verdict["script_path"] = {
        "captions_differ": captions["uncut"] != captions["cut"],
        "images": len(captions["uncut"]),
        "recap_image_nll_moved": max(moved.values()) if moved else 0.0,
        "recap_moved": bool(moved) and max(moved.values()) > 0.0,
    }

    failures = list(verdict.get("failures", []))
    if not verdict["recap_off_path"]["agrees"]:
        failures.append("the uncut ReCap-256 run does not reproduce the committed rows")
    if not verdict["script_path"]["captions_differ"]:
        failures.append(
            "the caption script produced the same captions with and without the cut, so "
            "--read-cut is recorded but not applied"
        )
    if not verdict["script_path"]["recap_moved"]:
        failures.append(
            "the ReCap scorer produced the same rows with and without the cut, so "
            "--read-cut is recorded but not applied"
        )
    verdict["failures"] = failures
    verdict["ok"] = not failures

    destination = args.output_dir or (
        args.repo / "experiments/2026-11-16-native-mask-generation/results/preflight"
    )
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"check-{args.arm}.json").write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({k: v for k, v in verdict.items() if k != "images"}, indent=2))
    if failures:
        raise SystemExit("preflight failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
