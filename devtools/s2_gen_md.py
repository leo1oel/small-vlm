"""Render the S2 campaign comparison table from logs/s2_bench/campaign.jsonl.

Design: data/s2-harness-inv-k7/report.md §4. Build: s2-harness-build-p9.
Analogous to devtools/gen_eval_md.py, but reads the normalized campaign.jsonl
(one row per arm/step, appended by devtools/s2_collect.py) and orders by an
explicit arm list. Emits:

  * the sheet-aligned HEADLINE table — S2 VMC / MMStar / im5 / captions/12 /
    verdict — the exact columns of firstmate's Results sheet; and
  * a DRILL-DOWN the headline hides — POPE, MMVP, the vmc_{general,reason,doc,
    ocr} breakdown, the assembly fingerprint (so a reviewer can see two rows
    share the inference path before trusting a head-to-head), and the pinned
    lmms_eval version.

Idempotent — re-run any time to refresh. Latest append per (arm, step) wins.

Usage:
    python devtools/s2_gen_md.py \
        [--campaign logs/s2_bench/campaign.jsonl] [--out logs/s2_bench/campaign.md]
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Explicit arm order for the campaign sheet (edit as arms are added). The
# initial S2 set is mdv2-{ce,pure} + stdmse plus the re-baselined anchors
# (sft-clip and the native encoder-free baseline). Unknown arms sort last,
# alphabetically, after everything listed here.
ARM_ORDER = [
    "sft-clip",
    "native-baseline",
    "mdv2-ce",
    "mdv2-pure",
    "stdmse",
    "nepafull",
    "nepacap",
    "motrepa",
    "motdistill",
]


def ak(arm: str) -> tuple[int, str]:
    for i, name in enumerate(ARM_ORDER):
        if arm == name or arm.startswith(name):
            return (i, arm)
    return (len(ARM_ORDER), arm)


def pct(v) -> str:
    return f"{v * 100:.1f}" if isinstance(v, (int, float)) else "–"


def raw(v) -> str:
    return "–" if v is None else str(v)


def load_rows(campaign: Path) -> list[dict]:
    """One row per (arm, step); the latest line wins (re-runs overwrite)."""
    latest: dict[tuple[str, int], dict] = {}
    for line in campaign.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        latest[(r.get("arm"), r.get("step"))] = r
    return sorted(latest.values(), key=lambda r: (ak(str(r.get("arm"))), r.get("step") or 0))


def fp_get(r: dict, key: str):
    return (r.get("fingerprint") or {}).get(key)


def experts_cell(r: dict) -> str:
    tags = []
    if fp_get(r, "visual_expert"):
        tags.append("MoT")
    if fp_get(r, "visual_expert_lora"):
        tags.append("vLoRA")
    if fp_get(r, "learnable_query"):
        tags.append("query")
    return "+".join(tags) if tags else "–"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default=str(ROOT / "logs/s2_bench/campaign.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "logs/s2_bench/campaign.md"))
    args = ap.parse_args()

    campaign = Path(args.campaign)
    if not campaign.exists():
        raise SystemExit(f"no campaign file at {campaign} (run devtools/s2_bench_eval.slurm first)")
    rows = load_rows(campaign)

    o = [
        "# small-vlm S2 campaign — real-benchmark comparison",
        "",
        "_Random baselines: VMCBench 25% · MMStar 25% · POPE 50% · MMVP 50%(single)/0%(pair)._",
        "_One fixed inference path per arm (report data/s2-harness-inv-k7 §3); "
        "`devtools/s2_gen_md.py` auto-generates this from `campaign.jsonl`._",
        "",
        "## Headline (Results-sheet columns)",
        "",
        "im5 = VMCBench-dev items whose source category ∈ "
        "{MMStar, ChartQA, RealWorldQA, VizWiz, DocVQA}, item-pooled (generate_until, no calibration). "
        "captions/12 is the manual 12-image grounded-caption spot-check; verdict is entered post-review.",
        "",
        "| arm | step | S2 VMC | MMStar | im5 | captions/12 | verdict |",
        "|---|--:|--:|--:|--:|:--:|:--:|",
    ]
    for r in rows:
        im5 = pct(r.get("im5"))
        if r.get("im5") is None and r.get("im5_n") == 0:
            im5 = "– (n=0)"
        o.append(
            f"| {r.get('arm')} | {r.get('step')} | **{pct(r.get('S2_VMC'))}** | "
            f"{pct(r.get('MMStar'))} | {im5} | {raw(r.get('captions_12'))} | "
            f"{raw(r.get('verdict')) if r.get('verdict') is not None else 'pending'} |"
        )

    o += [
        "",
        "## Drill-down (POPE / MMVP / VMC sub-categories)",
        "",
        "| arm | step | POPE | MMVP | vmc_general | vmc_reason | vmc_doc | vmc_ocr |",
        "|---|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for r in rows:
        o.append(
            f"| {r.get('arm')} | {r.get('step')} | {pct(r.get('POPE'))} | {pct(r.get('MMVP'))} | "
            f"{pct(r.get('vmc_general'))} | {pct(r.get('vmc_reason'))} | "
            f"{pct(r.get('vmc_doc'))} | {pct(r.get('vmc_ocr'))} |"
        )

    o += [
        "",
        "## Assembly fingerprint (does a head-to-head share the inference path?)",
        "",
        "_mask = cross_modal_mask_mode (non-`none` = eval-time 4D mask installed); "
        "experts = architectural routing (MoT / routed-LoRA / learnable query); "
        "distill = train-only teacher (inert at eval, recorded for provenance)._",
        "",
        "| arm | step | conv | mask | experts | cappa_frac | distill | lmms_eval | leaks |",
        "|---|--:|:--:|:--:|:--:|--:|:--:|:--:|:--|",
    ]
    for r in rows:
        distill = fp_get(r, "visual_distill_method") if fp_get(r, "visual_distill") else "–"
        leaks = r.get("leaks") or []
        o.append(
            f"| {r.get('arm')} | {r.get('step')} | {raw(fp_get(r, 'conversation_version'))} | "
            f"{raw(fp_get(r, 'cross_modal_mask_mode'))} | {experts_cell(r)} | "
            f"{raw(fp_get(r, 'cappa_parallel_fraction'))} | {raw(distill)} | "
            f"{raw(r.get('lmms_eval_version'))} | {('; '.join(leaks)) if leaks else '–'} |"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(o) + "\n")
    print(f"wrote {out} ({len(rows)} arm×step rows)")


if __name__ == "__main__":
    main()
