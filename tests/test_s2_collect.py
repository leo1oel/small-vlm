"""Unit tests for the S2 campaign collector (devtools/s2_collect.py).

Self-contained: builds a minimal lmms-eval result dir + checkpoint config in
tmp_path (no GPU, no lmms-eval install, stdlib-only), then pins the normalized
row schema, the metric extraction (incl. the ``<key>,<filter>`` suffix), the
item-pooled im5 computation, the assembly fingerprint, and the leak flags.
This is the offline validation of the harness's normalization layer — the same
path the GPU smoke exercises end-to-end.
"""

import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "s2_collect", Path(__file__).resolve().parents[1] / "devtools" / "s2_collect.py"
)
s2_collect = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(s2_collect)


def _write_result_dir(tmp_path: Path) -> Path:
    """A minimal lmms-eval output tree: results.json + vmcbench samples, nested
    one level (mirrors lmms-eval's <output>/<model_sanitized>/<ts>_*.json)."""
    d = tmp_path / "out" / "sft-clip__checkpoint-20000"
    d.mkdir(parents=True)
    results = {
        "results": {
            "vmcbench": {
                "average,none": 0.41,
                "general,none": 0.44,
                "reason,none": 0.42,
                "doc,none": 0.32,
                "ocr,none": 0.40,
                "average_stderr,none": 0.01,
            },
            "mmstar": {"average,none": 0.34},
            "pope": {"pope_accuracy,none": 0.60, "pope_f1_score,none": 0.61},
            "mmvp": {"mmvp_accuracy,none": 0.53, "mmvp_pair_accuracy,none": 0.20},
        },
        "configs": {
            t: {"generation_kwargs": {"max_new_tokens": 16, "temperature": 0.0, "do_sample": False}}
            for t in ("vmcbench", "mmstar", "pope", "mmvp")
        },
        "n-samples": {"vmcbench": 1000, "pope": 9000, "mmvp": 300, "mmstar": 1500},
        "lmms_eval_version": "fm/s2-harness-build-p9@v0.0.0-2",
        "git_hash": "deadbeef",
    }
    (d / "20260101_000000_results.json").write_text(json.dumps(results))
    # 5 vmcbench items: 2 MMStar (1 correct), 2 ChartQA (both correct), 1 MMMU
    # (correct, not in IM5). im5 = (1+2)/4 = 0.75 over 4 pooled items.
    samples = [
        {
            "doc_id": 0,
            "target": "A",
            "filtered_resps": "A",
            "average": {"question_id": 1, "category": "MMStar", "score": 1},
        },
        {
            "doc_id": 1,
            "target": "B",
            "filtered_resps": "C",
            "average": {"question_id": 2, "category": "MMStar", "score": 0},
        },
        {
            "doc_id": 2,
            "target": "C",
            "filtered_resps": "C",
            "average": {"question_id": 3, "category": "ChartQA", "score": 1},
        },
        {
            "doc_id": 3,
            "target": "D",
            "filtered_resps": "D",
            "average": {"question_id": 4, "category": "ChartQA", "score": 1},
        },
        {
            "doc_id": 4,
            "target": "A",
            "filtered_resps": "A",
            "average": {"question_id": 5, "category": "MMMU", "score": 1},
        },
    ]
    with open(d / "20260101_000000_samples_vmcbench.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    return tmp_path / "out"


def _write_ckpt(tmp_path: Path, **cfg) -> Path:
    base = {
        "conversation_version": "qwen_2_5",
        "cross_modal_mask_mode": "none",
        "cappa_parallel_fraction": 0.0,
        "visual_expert": False,
        "visual_expert_lora": False,
        "learnable_query": False,
        "visual_distill": True,
        "visual_distill_method": "mse",
        "image_position": "keep",
        "image_token_index": -200,
    }
    base.update(cfg)
    ck = tmp_path / "checkpoint-20000"
    ck.mkdir()
    (ck / "config.json").write_text(json.dumps(base))
    return ck


def test_row_schema_and_metrics(tmp_path, monkeypatch):
    rd = _write_result_dir(tmp_path)
    ck = _write_ckpt(tmp_path)
    monkeypatch.setattr(s2_collect, "installed_lmms_eval_version", lambda: None)
    row = s2_collect.build_row(str(rd), "sft-clip", 20000, str(ck), "0.7.2")

    assert row["arm"] == "sft-clip" and row["step"] == 20000
    # campaign metric columns (tolerating the ",none" filter suffix)
    assert row["S2_VMC"] == 0.41 and row["MMStar"] == 0.34
    assert row["POPE"] == 0.60 and row["MMVP"] == 0.53
    assert row["vmc_general"] == 0.44 and row["vmc_ocr"] == 0.40
    # provenance
    assert row["lmms_eval_version"] == "0.7.2" and row["lmms_eval_pin"] == "0.7.2"
    assert row["eval_code_ref"] == "fm/s2-harness-build-p9@v0.0.0-2"
    assert row["n_samples"]["mmstar"] == 1500
    # manual/human columns held null
    assert row["captions_12"] is None and row["verdict"] is None


def test_im5_item_pooled(tmp_path):
    rd = _write_result_dir(tmp_path)
    ck = _write_ckpt(tmp_path)
    row = s2_collect.build_row(str(rd), "sft-clip", 20000, str(ck), "0.7.2")
    # 4 items in {MMStar, ChartQA}; 3 correct -> item-pooled 0.75
    assert row["im5"] == 0.75
    assert row["im5_n"] == 4
    assert row["im5_vmc_total"] == 5


def test_latest_results_skips_run_missing_matching_samples(tmp_path):
    rd = _write_result_dir(tmp_path)
    ck = _write_ckpt(tmp_path)
    result_dir = rd / "sft-clip__checkpoint-20000"
    latest = json.loads((result_dir / "20260101_000000_results.json").read_text())
    latest["results"]["vmcbench"]["average,none"] = 0.99
    (result_dir / "20260102_000000_results.json").write_text(json.dumps(latest))

    row = s2_collect.build_row(str(rd), "sft-clip", 20000, str(ck), "0.7.2")

    assert row["S2_VMC"] == 0.41
    assert row["im5"] == 0.75
    assert row["im5_n"] == 4
    assert row["im5_vmc_total"] == 5


def test_latest_results_skips_run_without_vmcbench(tmp_path):
    rd = _write_result_dir(tmp_path)
    result_dir = rd / "sft-clip__checkpoint-20000"
    partial = {"results": {"pope": {"pope_accuracy,none": 0.99}}}
    (result_dir / "20260102_000000_results.json").write_text(json.dumps(partial))

    data, results_path = s2_collect.load_latest_results(str(rd))

    assert data["results"]["vmcbench"]["average,none"] == 0.41
    assert Path(results_path).name == "20260101_000000_results.json"


def test_latest_results_uses_timestamp_across_subdirectories(tmp_path):
    rd = _write_result_dir(tmp_path)
    current = rd / "sft-clip__checkpoint-20000" / "20260101_000000_results.json"
    stale_dir = rd / "stale"
    stale_dir.mkdir()
    (stale_dir / "20250101_000000_results.json").write_text(current.read_text())

    _, results_path = s2_collect.load_latest_results(str(rd))

    assert Path(results_path) == current


def test_im5_null_when_subset_empty(tmp_path):
    # A limited run that drew no IM5-category items -> im5 is null, not a crash.
    d = tmp_path / "out" / "arm__checkpoint-1"
    d.mkdir(parents=True)
    (d / "r_results.json").write_text(json.dumps({"results": {"vmcbench": {"average,none": 0.5}}}))
    with open(d / "r_samples_vmcbench.jsonl", "w") as f:
        f.write(json.dumps({"doc_id": 0, "average": {"category": "MMMU", "score": 1}}) + "\n")
    ck = _write_ckpt(tmp_path)
    row = s2_collect.build_row(str(tmp_path / "out"), "arm", 1, str(ck), "0.7.2")
    assert row["im5"] is None and row["im5_n"] == 0


def test_fingerprint_and_leaks(tmp_path):
    rd = _write_result_dir(tmp_path)
    # a contaminated arm: eval-time mask + cappa + MoT expert
    ck = _write_ckpt(
        tmp_path,
        cross_modal_mask_mode="bidir_image",
        cappa_parallel_fraction=0.75,
        visual_expert=True,
    )
    row = s2_collect.build_row(str(rd), "stdmse", 22500, str(ck), "0.7.2")
    fp = row["fingerprint"]
    assert fp["conversation_version"] == "qwen_2_5"
    assert fp["cross_modal_mask_mode"] == "bidir_image"
    assert fp["visual_distill_method"] == "mse"
    leaks = " | ".join(row["leaks"])
    assert "cross-modal mask ACTIVE (bidir_image)" in leaks
    assert "cappa_parallel_fraction>0" in leaks
    assert "visual_expert (MoT)" in leaks


def test_clean_arm_has_no_leaks(tmp_path):
    rd = _write_result_dir(tmp_path)
    ck = _write_ckpt(tmp_path)  # none / no cappa / dense
    row = s2_collect.build_row(str(rd), "mdv2-ce", 11905, str(ck), "0.7.2")
    assert row["leaks"] == []


def test_lmms_eval_provenance_mismatch_flagged(tmp_path, monkeypatch):
    rd = _write_result_dir(tmp_path)
    ck = _write_ckpt(tmp_path)
    monkeypatch.setattr(s2_collect, "installed_lmms_eval_version", lambda: "0.7.2")
    row = s2_collect.build_row(str(rd), "mdv2-ce", 11905, str(ck), "0.9.9")
    assert any("provenance mismatch" in x for x in row["leaks"])


def test_r0_is_intact_minus_swapped_per_metric():
    rows = [
        {"arm": "a", "step": 5, "image_condition": "intact", "POPE": 0.8, "CVBench": 0.6},
        {"arm": "a", "step": 5, "image_condition": "swapped", "POPE": 0.5, "CVBench": 0.55},
        {"arm": "a", "step": 5, "image_condition": "blank", "POPE": 0.52, "CVBench": None},
        {"arm": "b", "step": 5, "image_condition": "swapped", "POPE": 0.1},
    ]
    out = s2_collect.r0_summary(rows, "a", 5)
    assert out["conditions"] == ["blank", "intact", "swapped"]
    assert abs(out["metrics"]["POPE"]["R0"] - 0.3) < 1e-9
    assert abs(out["metrics"]["POPE"]["intact_minus_blank"] - 0.28) < 1e-9
    assert abs(out["metrics"]["CVBench"]["R0"] - 0.05) < 1e-9
    assert "intact_minus_blank" not in out["metrics"]["CVBench"]
