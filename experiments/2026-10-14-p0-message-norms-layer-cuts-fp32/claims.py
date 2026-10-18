"""P0.3's claim table: each Table 8, 11 and 12 claim in claims.json, on the bf16-era
checkpoints (E5's outputs, scored here with the same code) and on the fp32 checkpoints,
with paired bootstrap intervals and the decision rule of the spec.

  python experiments/2026-10-14-p0-message-norms-layer-cuts-fp32/claims.py <ROOT> <E5 dir> <out dir>

<ROOT> is the experiment's output root (handoff/, messages-<set>/, cuts-<set>/), <E5 dir>
holds E5's bf16-era handoff outputs (control/, conditional/, external/).
"""

from __future__ import annotations

import json
import sys
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from cuts_stats import load_cuts
from eval_stats import mean_bootstrap, paired_mean_difference, paired_ratio_difference
from geometry_stats import draw_counts, interval

HERE = Path(__file__).resolve().parent
DRAWS = 10_000


def status(published: float | None, diff: dict[str, Any]) -> str:
    low, high = diff["ci95"]
    sign = np.sign(diff["difference"])
    if published is None:
        return "new, " + ("positive" if low > 0 else "negative" if high < 0 else "covers zero")
    if low <= 0 <= high:
        return "unsupported"
    return "holds" if sign == np.sign(published) else "reversed"


class Sources:
    def __init__(self, root: Path, e5: Path, bf16_names: dict[str, str]):
        self.root, self.e5, self.bf16_names = root, e5, bf16_names

    def handoff_dir(self, arm: str, era: str) -> Path:
        if era == "bf16":
            return self.e5 / self.bf16_names[arm]
        return self.root / "handoff" / arm

    @cache  # noqa: B019 - one instance per run
    def summary(self, directory: Path) -> dict[str, Any]:
        return json.loads((directory / "summary.json").read_text())

    @cache  # noqa: B019
    def feature(self, directory: Path, key: str) -> np.ndarray:
        with np.load(directory / "features.npz") as data:
            return np.asarray(data[key], dtype=np.float64)

    def classes(self, directory: Path, key: str) -> np.ndarray:
        return np.asarray(self.summary(directory)["metrics"][key]["class_accuracy"])

    @cache  # noqa: B019
    def caption_write(self, data_set: str, arm: str, first: int, last: int) -> np.ndarray:
        path = self.root / f"messages-{data_set}" / arm / "geometry_features.npz"
        with np.load(path) as data:
            per_layer = data["per_image_write"]  # (layers L01.., images)
        return per_layer[first - 1 : last].mean(0).astype(np.float64)

    @cache  # noqa: B019
    def cuts(self, data_set: str, arm: str) -> dict[str, Any]:
        return load_cuts(self.root / f"cuts-{data_set}" / f"{arm}.jsonl")


def handoff_claim(claim: dict[str, Any], sources: Sources, era: str) -> dict[str, Any] | None:
    kind = claim["kind"]
    arms = [claim["arm"]] if kind == "handoff_keys" else [claim["a"], claim["b"]]
    if era == "bf16" and any(arm not in sources.bf16_names for arm in arms):
        return None
    if kind == "handoff_keys":
        directory = sources.handoff_dir(claim["arm"], era)
        a, b = sources.classes(directory, claim["a"]), sources.classes(directory, claim["b"])
    elif kind == "handoff_arms":
        a = sources.classes(sources.handoff_dir(claim["a"], era), claim["key"])
        b = sources.classes(sources.handoff_dir(claim["b"], era), claim["key"])
    else:
        prefix = "write" if kind == "handoff_write" else "attention_image_mass"
        key = f"{prefix}_{claim['layer']:02d}"
        a = sources.feature(sources.handoff_dir(claim["a"], era), key)
        b = sources.feature(sources.handoff_dir(claim["b"], era), key)
    return paired_mean_difference(a, b, draws=DRAWS)


def caption_write_claim(claim: dict[str, Any], sources: Sources) -> dict[str, Any]:
    first, last = (int(x.lstrip("L")) for x in claim["layers"].split("-"))
    a = sources.caption_write(claim["set"], claim["a"], first, last)
    b = sources.caption_write(claim["set"], claim["b"], first, last)
    out = paired_mean_difference(a, b, draws=DRAWS)
    out["a_value"], out["b_value"] = float(a.mean()), float(b.mean())
    return out


def gap_rows(data: dict[str, Any], cut: str) -> np.ndarray:
    column = data["cuts"].index(cut)
    return data["shuffled"][:, column] - data["correct"][:, column]


def cuts_gap_claim(claim: dict[str, Any], sources: Sources) -> dict[str, Any]:
    a, b = sources.cuts(claim["set"], claim["a"]), sources.cuts(claim["set"], claim["b"])
    if not np.array_equal(a["keys"], b["keys"]):
        raise ValueError("cut scorings cover other images")
    return paired_ratio_difference(
        gap_rows(a, claim["cut"]), a["tokens"], gap_rows(b, claim["cut"]), b["tokens"], draws=DRAWS
    )


def lost_share(data: dict[str, Any], cut: str) -> dict[str, Any]:
    counts = draw_counts(len(data["keys"]), DRAWS, 20261014)
    none, cut_gap = counts @ gap_rows(data, "none"), counts @ gap_rows(data, cut)
    return interval(1.0 - cut_gap / none)


def gap_value(data: dict[str, Any], cut: str) -> dict[str, Any]:
    counts = draw_counts(len(data["keys"]), DRAWS, 20261014)
    return interval(counts @ gap_rows(data, cut) / (counts @ data["tokens"]))


def evaluate(root: Path, e5: Path) -> dict[str, Any]:
    spec = json.loads((HERE / "claims.json").read_text())
    sources = Sources(root, e5, spec["bf16_handoff"])
    rows = []
    for claim in spec["claims"]:
        kind = claim["kind"]
        row: dict[str, Any] = {"id": claim["id"], "table": claim["table"], "text": claim["text"]}
        if kind.startswith("handoff"):
            bf16 = handoff_claim(claim, sources, "bf16")
            fp32 = handoff_claim(claim, sources, "fp32")
            reference = bf16["difference"] if bf16 else claim["published"]
            row.update(bf16_measured=bf16, published=claim["published"], fp32=fp32)
            row["status"] = status(reference, fp32)
        elif kind == "caption_write":
            fp32 = caption_write_claim(claim, sources)
            row.update(published=None, fp32=fp32, status=status(None, fp32))
        elif kind == "cuts_gap":
            fp32 = cuts_gap_claim(claim, sources)
            row.update(published=claim["published"], fp32=fp32)
            row["status"] = status(claim["published"], fp32)
        elif kind == "cuts_lost":
            per = {}
            for data_set in claim["sets"]:
                for arm in claim["arms"]:
                    data = sources.cuts(data_set, arm)
                    shares = {cut: lost_share(data, cut) for cut in claim["cuts"]}
                    both = all(s["ci95"][0] > 0 for s in shares.values())
                    per[f"{data_set}/{arm}"] = {
                        **shares,
                        "status": "holds" if both else "unsupported",
                    }
            row.update(published=claim["published"], fp32=per)
            row["status"] = (
                "holds" if all(v["status"] == "holds" for v in per.values()) else "mixed"
            )
        elif kind == "cuts_full":
            per = {
                f"{data_set}/{arm}": gap_value(sources.cuts(data_set, arm), claim["cut"])
                for data_set in claim["sets"]
                for arm in claim["arms"]
            }
            row.update(published=claim["published"], fp32=per, status="sanity")
        else:
            raise ValueError(f"unknown claim kind {kind}")
        rows.append(row)
    contrasts = {}
    for layer in (14, 21, 28):
        key = f"write_{layer:02d}"
        contrasts[f"write L{layer}: control - control-bf16"] = paired_mean_difference(
            sources.feature(sources.handoff_dir("control-bf16", "fp32"), key),
            sources.feature(sources.handoff_dir("control", "fp32"), key),
            draws=DRAWS,
        )
    for data_set in ("coco1000", "recap256"):
        a, b = sources.cuts(data_set, "control-bf16"), sources.cuts(data_set, "control")
        contrasts[f"no-cut gap {data_set}: control - control-bf16"] = paired_ratio_difference(
            gap_rows(a, "none"), a["tokens"], gap_rows(b, "none"), b["tokens"], draws=DRAWS
        )
    levels = {}
    for arm in ("control", "conditional", "control-bf16", "external-arm-e", "direct-ce"):
        directory = sources.handoff_dir(arm, "fp32")
        levels[arm] = {
            f"write_{layer:02d}": mean_bootstrap(sources.feature(directory, f"write_{layer:02d}"))
            for layer in (1, 7, 14, 21, 28)
        }
        metrics = sources.summary(directory)["metrics"]
        levels[arm].update(
            {
                key: metrics[key]["accuracy"]
                for key in ("image_message_28", "text_hidden_28", "gain_8", "gain_64")
            }
        )
    return {"claims": rows, "contrasts": contrasts, "levels": levels}


def fmt(diff: dict[str, Any] | None, scale: float = 1.0) -> str:
    if not diff:
        return "-"
    low, high = diff["ci95"]
    return f"{diff['difference'] * scale:+.3f} [{low * scale:+.3f}, {high * scale:+.3f}]"


def markdown(result: dict[str, Any]) -> str:
    lines = [
        "| Claim | Table | What | bf16 era | fp32 | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in result["claims"]:
        if isinstance(row["fp32"], dict) and "difference" in row["fp32"]:
            bf16 = (
                fmt(row.get("bf16_measured"))
                if row.get("bf16_measured")
                else ("-" if row["published"] is None else f"{row['published']:+.3f} (published)")
            )
            lines.append(
                f"| {row['id']} | {row['table']} | {row['text']} | {bf16} | {fmt(row['fp32'])} | {row['status']} |"
            )
        else:
            cells = []
            for name, value in row["fp32"].items():
                if "value" in value:
                    cells.append(f"{name} {value['value']:+.3f}")
                else:
                    shares = [v for k, v in value.items() if k != "status"]
                    cells.append(name + " " + "/".join(f"{s['value']:.2f}" for s in shares))
            lines.append(
                f"| {row['id']} | {row['table']} | {row['text']} | see claims.json | {'; '.join(cells)} | {row['status']} |"
            )
    lines += ["", "| Contrast | Difference [95% CI] |", "| --- | --- |"]
    lines += [f"| {name} | {fmt(diff)} |" for name, diff in result["contrasts"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    root, e5, out = (Path(x) for x in sys.argv[1:4])
    result = evaluate(root, e5)
    out.mkdir(parents=True, exist_ok=True)
    (out / "claims.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "claims.md").write_text(markdown(result))
    print(markdown(result))


if __name__ == "__main__":
    main()
