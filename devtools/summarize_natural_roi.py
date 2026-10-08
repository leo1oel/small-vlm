"""Join blinded labels to natural ROI conditions and bootstrap by image."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

RAW = Path("/gpfs/scrubbed/jiawei/vision-distill-stage1/fact-natural-roi-20260922.json")
KEY = Path("artifacts/natural-roi-blind-key-20260922.json")
LABELS = Path("artifacts/natural-roi-blinded-labels-20260922.json")
OUT = Path("artifacts/natural-roi-results-20260922.json")


def main():
    raw = json.loads(RAW.read_text())
    assert raw["complete"]
    key = json.loads(KEY.read_text())
    blinded = json.loads(LABELS.read_text())
    assert len(blinded) == len(key) == 88
    labels = {(key[r["id"]]["manifest_index"], key[r["id"]]["condition"]): r for r in blinded}
    # Parent review is NOT blind. Preserve initial decisions for sensitivity analysis.
    adjudications = {
        (
            75,
            "own_roi",
        ): "The complete phrase 'a large green leafy vegetable' explicitly describes the queried leafy vegetables.",
        (
            189,
            "own_roi",
        ): "The complete phrase 'a large green leafy vegetable' explicitly describes the queried leafy vegetables.",
    }
    rows = []
    for r in raw["rows"]:
        record = {
            k: r[k]
            for k in (
                "manifest_index",
                "image",
                "subject",
                "color",
                "domain",
                "patches",
                "other_color",
            )
        }
        record["conditions"] = {}
        for name in ("baseline", "own_roi", "other_roi"):
            if name not in r["conditions"]:
                continue
            l = labels[(r["manifest_index"], name)]
            reason = adjudications.get((r["manifest_index"], name))
            c = r["conditions"][name]
            lp = c["prefill_color_logprobs"]
            record["conditions"][name] = {
                "text": c["text"],
                "blind_label": l["label"],
                "label": "correct" if reason else l["label"],
                "reason": reason or l["reason"],
                "parent_adjudication": bool(reason),
                "candidate_prediction": max(lp, key=lp.get),
                "candidate_correct": max(lp, key=lp.get) == r["color"],
                "gold_logprob": lp[r["color"]],
                "gold_vs_other_margin": lp[r["color"]] - lp[r["other_color"]]
                if r["other_color"]
                else None,
            }
        rows.append(record)
    counts = {}
    for name in ("baseline", "own_roi", "other_roi"):
        conditions = [r["conditions"][name] for r in rows if name in r["conditions"]]
        counts[name] = {
            "n": len(conditions),
            "labels": dict(Counter(c["label"] for c in conditions)),
            "blind_labels": dict(Counter(c["blind_label"] for c in conditions)),
            "candidate_correct": sum(c["candidate_correct"] for c in conditions),
        }
    images = sorted({r["image"] for r in rows})
    grouped = [[r for r in rows if r["image"] == image] for image in images]
    rng = np.random.default_rng(922)
    draws = rng.integers(0, len(images), size=(5000, len(images)))

    def delta(r, label_key):
        return int(r["conditions"]["own_roi"][label_key] == "correct") - int(
            r["conditions"]["baseline"][label_key] == "correct"
        )

    intervals = {}
    for label_key in ("label", "blind_label"):
        ds = []
        for draw in draws:
            sample = [r for g in draw for r in grouped[g]]
            ds.append(sum(delta(r, label_key) for r in sample) / len(sample))
        intervals[label_key] = {
            "delta": sum(delta(r, label_key) for r in rows) / len(rows),
            "image_bootstrap_95ci": np.quantile(ds, [0.025, 0.975]).tolist(),
        }
    summary = {
        "raw_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(),
        "input_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (KEY, LABELS)},
        "facts": len(rows),
        "images": len(images),
        "counts": counts,
        "domains": dict(Counter(r["domain"] for r in rows)),
        "repair": sum(delta(r, "label") == 1 for r in rows),
        "harm": sum(delta(r, "label") == -1 for r in rows),
        "intervals": intervals,
        "bootstrap": {
            "unit": "image",
            "draws": 5000,
            "seed": 922,
            "metric": "fact-weighted accuracy difference",
        },
        "gold_logprob_mean_change": float(
            np.mean(
                [
                    r["conditions"]["own_roi"]["gold_logprob"]
                    - r["conditions"]["baseline"]["gold_logprob"]
                    for r in rows
                ]
            )
        ),
        "paired_candidate_margins": {
            name: float(
                np.mean(
                    [
                        r["conditions"][name]["gold_vs_other_margin"]
                        for r in rows
                        if "other_roi" in r["conditions"]
                    ]
                )
            )
            for name in ("baseline", "own_roi", "other_roi")
        },
        "control_tokens_and_logprobs_exact": all(
            r["conditions"][name]["token_ids"] == r["conditions"]["baseline"]["token_ids"]
            and r["conditions"][name]["prefill_color_logprobs"]
            == r["conditions"]["baseline"]["prefill_color_logprobs"]
            for r in raw["rows"]
            for name in ("baseline_repeat", "self")
        ),
        "rows": rows,
        "limits": [
            "Oracle rectangles; no automatic region selection.",
            "Short fixed-prefix continuations, not free captions or CAPEval.",
            "Natural test examples were previously inspected in diagnostic design; not a new untouched test cohort.",
            "Bootstrap is conditional on one model and selected annotations; it does not include training seed or labeling uncertainty.",
            "Two explicit same-subject color statements were corrected by a nonblind parent; initial blind scores are retained.",
        ],
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
