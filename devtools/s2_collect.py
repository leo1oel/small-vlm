"""Normalize one arm's lmms-eval S2 output into the campaign results schema.

Design: data/s2-harness-inv-k7/report.md §3.5. Build: s2-harness-build-p9.

Reads the lmms-eval ``<result-dir>/**/<ts>_results.json`` a s2_bench_eval.slurm
run produced, the per-sample ``*_samples_vmcbench.jsonl`` dump, and the
checkpoint's ``config.json``, and appends ONE row to campaign.jsonl that carries

  (a) the campaign metric columns (S2 VMC + vmc subcats, MMStar, POPE, MMVP);
  (b) im5 — the VMCBench-dev subset whose SOURCE category is one of the five
      {MMStar, ChartQA, RealWorldQA, VizWiz, DocVQA}, item-pooled accuracy,
      scored from THIS run's own generate_until VMCBench per-item results
      (firstmate ruling: Option A, no new tasks, no calibration — the
      re-baselined CLIP/native anchors become the comparison set); and
  (c) the *assembly fingerprint* — the inference-affecting config fields — so
      any cross-arm comparison can see, in the same row, whether two arms were
      actually measured through the same path.

Usage:
    python devtools/s2_collect.py --result-dir logs/s2_bench/mdv2-ce__checkpoint-11905 \
        --arm mdv2-ce --step 11905 --ckpt /.../checkpoint-11905 \
        --lmms-eval-pin 0.7.2 --append logs/s2_bench/campaign.jsonl
"""

import argparse
import glob
import importlib.metadata
import json
from pathlib import Path

# Fields that change the inference-time forward pass. Two arms are ONLY
# apples-to-apples if these match (except intentional architecture arms, which
# are recorded but never "normalized away" — the arm IS the architecture).
FINGERPRINT_FIELDS = [
    "conversation_version",  # prompt/template (must match across arms)
    "cross_modal_mask_mode",  # none|prefix_lm|img2q_window|bidir_image (eval-time mask; §2 leak #3)
    "cross_modal_mask_window",
    "cappa_parallel_fraction",  # train-only regularizer; MUST be inert at eval (§2 leak #2)
    "visual_expert",  # MoT untie — architectural, routed at eval prefill
    "visual_expert_lora",  # routed-LoRA sibling — architectural, routed at eval prefill
    "learnable_query",  # BREEN query block — architectural, injected at eval
    "visual_distill",  # bool: distill head present (train-only loss; inert at eval)
    "visual_distill_method",  # eve|repa|mse|softdepth|... (train-only; recorded for provenance)
    "image_position",  # keep|sandwich|random (prompt layout)
    "image_token_index",
]

# task -> (metric key that populates the campaign column, column name).
# Metric keys VERIFIED against lmms-eval 0.7.2 task source:
#   vmcbench -> "average" (4-cat mean; process_results returns per-item
#               {"average": {"category","score"}, <coarse>: {...}})
#   mmstar   -> "average" (mmstar_process_results returns {"average": {...},
#               <l2_category>: {...}}; overall-accuracy key is "average")
#   pope     -> "pope_accuracy";  mmvp -> "mmvp_accuracy"
CAMPAIGN_METRICS = {
    "vmcbench": ("average", "S2_VMC"),
    "mmstar": ("average", "MMStar"),
    "pope": ("pope_accuracy", "POPE"),
    "mmvp": ("mmvp_accuracy", "MMVP"),
    # CV-Bench (tier B of the 2026-10 campaign); its two halves are separate tasks,
    # and the CVBench column is their mean, as the benchmark reports it.
    "cv_bench_2d": ("cv_bench_acc", "CVBench_2D"),
    "cv_bench_3d": ("cv_bench_acc", "CVBench_3D"),
}
# The tier-B image conditions (devtools/eval_tier_b.sh): the real image, a gray image of
# the same size, and another item's image. R0 = intact minus swapped accuracy.
IMAGE_CONDITIONS = ("intact", "blank", "swapped")
METRIC_COLUMNS = [col for _, col in CAMPAIGN_METRICS.values()] + ["CVBench"]

# im5: the five VMCBench SOURCE-dataset categories (fine-grained d["category"],
# NOT VMCBench's coarse general/reason/doc/ocr grouping). item-pooled.
IM5_CATEGORIES = {"MMStar", "ChartQA", "RealWorldQA", "VizWiz", "DocVQA"}


def _vmcbench_samples_path(results_path: str | Path) -> Path:
    path = Path(results_path)
    return path.with_name(f"{path.name.removesuffix('_results.json')}_samples_vmcbench.jsonl")


def load_latest_results(result_dir: str) -> tuple[dict, str]:
    """Latest complete ``<ts>_results.json`` run under result_dir."""
    hits = glob.glob(str(Path(result_dir) / "**" / "*_results.json"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"no *_results.json under {result_dir}")
    for path in sorted(hits, key=lambda hit: Path(hit).name, reverse=True):
        data = json.loads(Path(path).read_text())
        has_vmcbench = "vmcbench" in (data.get("results") or {})
        if has_vmcbench and _vmcbench_samples_path(path).is_file():
            return data, path
    raise FileNotFoundError(f"no *_results.json with matching VMCBench samples under {result_dir}")


def installed_lmms_eval_version() -> str | None:
    """The lmms-eval version actually installed at collect time — the AUTHORITATIVE
    provenance. lmms-eval writes ``lmms_eval_version``/``git_hash`` into the result
    JSON from the CURRENT-DIR git repo (here the small-vlm checkout, e.g.
    ``fm/s2-harness-build-p9@v0.0.0-2``), NOT from its own package, so that JSON
    field is the small-vlm eval-code ref, not the framework version. Since
    s2_bench_eval.slurm hard-fails unless this equals the pin, any collected row
    was produced by the pinned version."""
    try:
        return importlib.metadata.version("lmms-eval")
    except importlib.metadata.PackageNotFoundError:
        return None


def _metric(mets: dict, key: str):
    """Pull ``key`` out of an lmms-eval ``results.<task>`` dict, tolerating the
    ``<key>,<filter>`` suffix lmms-eval appends (e.g. ``average,none``)."""
    return next((v for k, v in mets.items() if k.split(",")[0] == key), None)


def fingerprint(ckpt: str) -> dict:
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    return {k: cfg.get(k, None) for k in FINGERPRINT_FIELDS}


def flag_leaks(fp: dict) -> list[str]:
    """Human-readable warnings when a row is NOT on the uniform pure-AR path.

    ANY non-``none`` cross_modal_mask_mode installs a 4D mask at generation
    prefill (modeling_vlm.generate() line ``if xmodal_mode != "none"``), so it
    is a genuine eval-time graph difference, not an inert train-only field.
    """
    out = []
    mode = str(fp.get("cross_modal_mask_mode") or "none")
    if mode != "none":
        out.append(f"eval-time cross-modal mask ACTIVE ({mode}) — NOT pure causal AR")
    if float(fp.get("cappa_parallel_fraction") or 0.0) > 0.0:
        out.append(
            "cappa_parallel_fraction>0 recorded — [MASK] must stay inert at eval "
            "(generate() installs no cappa mask; verify if the model code changes)"
        )
    for arch, label in (
        ("visual_expert", "visual_expert (MoT)"),
        ("visual_expert_lora", "visual_expert_lora (routed-LoRA)"),
        ("learnable_query", "learnable_query (BREEN)"),
    ):
        if fp.get(arch):
            out.append(f"architectural: {label} routed at eval — NOT a drop-in vs a dense arm")
    return out


def _load_vmcbench_samples(results_path: str) -> list[dict]:
    """Per-item dump matching the selected ``*_results.json`` timestamp."""
    samples_path = _vmcbench_samples_path(results_path)
    if not samples_path.is_file():
        return []
    return [json.loads(line) for line in samples_path.read_text().splitlines() if line.strip()]


def _item_category_score(sample: dict) -> tuple[str | None, float | None]:
    """Extract (source_category, correctness) from one VMCBench sample line.

    lmms-eval's vmcbench process_results attaches, per item, a metric dict that
    carries both the SOURCE-dataset ``category`` (MMStar/ChartQA/...) and the
    0/1 ``score`` — under the "average" metric (present for every item) and its
    coarse-category metric. Prefer "average"; fall back to any such dict, then
    to top-level doc/category + a filtered_resps==target comparison."""
    for key in ("average", "vmcbench", "acc"):
        v = sample.get(key)
        if isinstance(v, dict) and "score" in v:
            cat = v.get("category")
            return (str(cat) if cat is not None else None, float(v["score"]))
    doc = sample.get("doc") if isinstance(sample.get("doc"), dict) else {}
    cat = doc.get("category") or sample.get("category")
    fr, tgt = sample.get("filtered_resps"), sample.get("target")
    if isinstance(fr, list):
        fr = fr[0] if fr else None
    score = None if (fr is None or tgt is None) else float(str(fr).strip() == str(tgt).strip())
    return (str(cat) if cat is not None else None, score)


def compute_im5(results_path: str) -> tuple[float | None, int, int]:
    """im5 = item-pooled accuracy over the VMCBench items whose SOURCE category
    is one of IM5_CATEGORIES. Returns (accuracy_or_None, n_in_subset, n_total).
    None when the subset is empty (e.g. a --limit smoke that drew no IM5 items)
    or when VMCBench was not in the task set."""
    samples = _load_vmcbench_samples(results_path)
    hit = 0.0
    n = 0
    for s in samples:
        cat, score = _item_category_score(s)
        if cat in IM5_CATEGORIES and score is not None:
            n += 1
            hit += score
    return ((hit / n) if n else None, n, len(samples))


def build_row(
    result_dir: str,
    arm: str,
    step: int,
    ckpt: str,
    lmms_eval_pin: str | None,
    image_condition: str = "intact",
) -> dict:
    data, results_path = load_latest_results(result_dir)
    results = data.get("results", {})
    configs = data.get("configs", {})

    row: dict = {"arm": arm, "step": int(step), "ckpt": ckpt, "image_condition": image_condition}
    # provenance / reproducibility. lmms_eval_version = the INSTALLED framework
    # version (authoritative); fall back to the run's required pin when the package
    # is not importable (e.g. an analysis-only env). eval_code_ref/git_hash are
    # what lmms-eval actually records in the JSON — the small-vlm eval-code repo
    # (CWD git), useful to know which harness commit produced the row.
    row["lmms_eval_version"] = installed_lmms_eval_version() or (
        lmms_eval_pin.lstrip("v") if lmms_eval_pin else None
    )
    row["lmms_eval_pin"] = lmms_eval_pin
    row["eval_code_ref"] = data.get("lmms_eval_version")  # small-vlm branch@scm (CWD git)
    row["git_hash"] = data.get("git_hash")  # small-vlm eval-code commit (CWD git)
    row["results_json"] = results_path
    row["gen_kwargs"] = {t: configs.get(t, {}).get("generation_kwargs") for t in CAMPAIGN_METRICS}
    row["n_samples"] = {t: (data.get("n-samples", {}) or {}).get(t) for t in CAMPAIGN_METRICS}

    # campaign metric columns
    for task, (key, col) in CAMPAIGN_METRICS.items():
        row[col] = _metric(results.get(task, {}), key)
    halves = [row["CVBench_2D"], row["CVBench_3D"]]
    row["CVBench"] = None if None in halves else sum(halves) / 2
    # VMCBench sub-categories (the vmc_* breakdown behind the S2 VMC headline)
    vmc = results.get("vmcbench", {})
    for sub in ("general", "reason", "doc", "ocr"):
        row[f"vmc_{sub}"] = _metric(vmc, sub)

    # im5 — computed column (firstmate ruling: Option A). NULL only if empty.
    im5_acc, im5_n, vmc_n = compute_im5(results_path)
    row["im5"] = im5_acc
    row["im5_n"] = im5_n  # items pooled into im5 (250 on the full 1000-item dev set)
    row["im5_vmc_total"] = vmc_n  # vmcbench items seen (sanity vs --limit)

    # assembly fingerprint + leak flags
    fp = fingerprint(ckpt)
    row["fingerprint"] = fp
    row["leaks"] = flag_leaks(fp)
    ver = row["lmms_eval_version"]
    ver_base = str(ver).split("+")[0].split(".dev")[0] if ver else None
    if lmms_eval_pin and ver_base and ver_base != lmms_eval_pin.lstrip("v"):
        row["leaks"].append(
            f"installed lmms-eval {ver!r} != pin {lmms_eval_pin!r} — provenance mismatch"
        )

    # manually-scored / human columns (report §4 Q2): captions/12 is the S1-adjacent
    # 12-image grounded-caption spot-check (stays manual); verdict is entered post-hoc.
    row["captions_12"] = None
    row["verdict"] = None
    return row


def r0_summary(rows: list[dict], arm: str, step: int) -> dict:
    """Per metric: the accuracy under each image condition, and R0 = intact - swapped
    (and intact - blank), from the newest row of each condition for this arm and step."""
    latest: dict[str, dict] = {}
    for row in rows:
        if row.get("arm") == arm and int(row.get("step", -1)) == int(step):
            latest[row.get("image_condition", "intact")] = row
    out: dict = {"arm": arm, "step": int(step), "conditions": sorted(latest), "metrics": {}}
    for col in METRIC_COLUMNS:
        values = {c: latest[c].get(col) for c in IMAGE_CONDITIONS if c in latest}
        entry: dict = dict(values)
        intact = values.get("intact")
        for other, name in (("swapped", "R0"), ("blank", "intact_minus_blank")):
            if intact is not None and values.get(other) is not None:
                entry[name] = intact - values[other]
        out["metrics"][col] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-dir")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--step", required=True)
    ap.add_argument("--ckpt")
    ap.add_argument(
        "--lmms-eval-pin", default=None, help="expected lmms-eval version (provenance check)"
    )
    ap.add_argument("--image-condition", choices=IMAGE_CONDITIONS, default="intact")
    ap.add_argument("--append", default=None, help="append the row as JSONL here")
    ap.add_argument(
        "--r0-from",
        help="instead of collecting, summarize this campaign.jsonl's rows of --arm/--step "
        "across image conditions (R0) into --output",
    )
    ap.add_argument("--output", help="where --r0-from writes its JSON")
    args = ap.parse_args()

    if args.r0_from:
        rows = [json.loads(line) for line in Path(args.r0_from).read_text().splitlines() if line]
        summary = r0_summary(rows, args.arm, int(args.step))
        print(json.dumps(summary, indent=2))
        if args.output:
            Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
        return
    if not args.result_dir or not args.ckpt:
        ap.error("--result-dir and --ckpt are required unless --r0-from is given")
    row = build_row(
        args.result_dir, args.arm, args.step, args.ckpt, args.lmms_eval_pin, args.image_condition
    )
    print(json.dumps(row, indent=2))
    if args.append:
        Path(args.append).parent.mkdir(parents=True, exist_ok=True)
        with open(args.append, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
