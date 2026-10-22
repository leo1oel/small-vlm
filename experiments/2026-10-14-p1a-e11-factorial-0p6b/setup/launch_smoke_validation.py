import os,json,hashlib,math
from pathlib import Path
def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(8 << 20), b""):
            value.update(part)
    return value.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def expected_captions():
    checklist = Path(os.environ["VLM_BENCHMARKS"]) / "CAPEval/data/checklist.jsonl"
    names = [json.loads(line)["img_path"] for line in checklist.read_text().splitlines() if line.strip()][:4]
    if len(names) != 4 or len(set(names)) != 4:
        raise ValueError("CAPEval needs four distinct checklist images")
    return names

def validate_eval(output):
    coco = read(output / "coco1000.json")
    captions = read(output / "capeval-captions.json")
    meta = read(output / "capeval-captions.metadata.json")
    provenance = read(output / "capeval-captions.provenance.json")
    expected = read(Path(os.environ["VLM_COCO1000"]) / "manifest.json")["samples"][:4]
    if (coco.get("checkpoint") != os.environ["CHECKPOINT"] or coco.get("sdpa_backend") != "math"
            or len(coco.get("rows", [])) != 4
            or [row.get("key") for row in coco["rows"]] != [row["key"] for row in expected]
            or coco.get("checkpoint_config_sha256") != digest(Path(os.environ["CHECKPOINT"]) / "config.json")):
        raise ValueError("COCO result is not the expected checkpoint/four math-SDPA scores")
    for row in coco["rows"]:
        if row.get("target_tokens", 0) <= 0 or any(
                not isinstance(row.get(name + "_nll_sum"), (int, float))
                or not math.isfinite(row[name + "_nll_sum"])
                for name in ("correct", "shuffled", "blank")):
            raise ValueError("COCO row lacks finite scored tokens")
    if (not isinstance(captions, dict) or set(captions) != set(expected_captions())
            or any(not isinstance(value, str) or not value.strip() for value in captions.values())
            or meta.get("num_images") != 4 or meta.get("checkpoint") != os.environ["CHECKPOINT"]
            or meta.get("decoding", {}).get("max_new_tokens") != 1024
            or meta.get("decoding", {}).get("do_sample") is not False
            or meta.get("disabled_reader_layers") != []
            or provenance.get("checkpoint") != os.environ["CHECKPOINT"]
            or provenance.get("settings") != {"max_new_tokens": 1024, "disabled_reader_layers": []}):
        raise ValueError("CAPEval output is not four complete original greedy captions")
    if not (output / "checkpoint-sha256.txt").read_text().strip():
        raise ValueError("original checkpoint hash provenance missing")
    return {"coco_rows": 4, "caption_count": 4, "coco_aggregate": coco.get("aggregate")}

def validate_judge(output):
    def jsonl(name):
        return [json.loads(line) for line in (output / name).read_text().splitlines() if line.strip()]
    prepared, rows = jsonl("prepared.jsonl"), jsonl("evaluate.jsonl")
    metadata = read(output / "judge_metadata.json")
    expected = {row["image_id"]: row for row in prepared}
    if (len(prepared) != 4 or len(expected) != 4 or len(rows) != 4
            or len({row.get("image_id") for row in rows}) != 4
            or {row.get("image_id") for row in rows} != set(expected)
            or metadata.get("num_images") != 4 or metadata.get("captions") != os.environ["CAPTIONS"]
            or metadata.get("official_capeval_commit") != "4097b9c8f246609b426f14791caf9f74e7e44657"):
        raise ValueError("judge output is missing four distinct expected images or provenance")
    for row in rows:
        unit = expected[row["image_id"]]
        count = len(unit["checklist_items"])
        verdicts = row.get("gt_verdicts", [])
        if (row.get("status") != "ok" or row.get("model_id") != os.environ["MODEL_NAME"]
                or row.get("caption") != unit["caption"] or row.get("total1") != count
                or len(verdicts) != count or sorted(v.get("item_index", -1) for v in verdicts) != list(range(count))
                or any(v.get("verdict") not in ("yes", "no", "not_mentioned") for v in verdicts)):
            raise ValueError("judge contains an incomplete, duplicate or mismatched image result")
    total = sum(row["total1"] for row in rows)
    if total <= 0 or metadata.get("num_checklist_items") != total:
        raise ValueError("judge checklist total mismatch")
    return {"judged_images": 4, "checklist_items": total, "judge_metadata_file": "judge_metadata.json"}

out=Path(os.environ["EVAL_OUTPUT"])
result={"status":"passed", "eval":validate_eval(out), "judge":validate_judge(out/"judge/pass-1")}
result["output_sha256"]={str(p):digest(p) for p in out.rglob("*") if p.is_file() and p.suffix in (".json",".jsonl")}
with (Path(os.environ["VLM_WORKER_DIR"])/"launch-smoke-evaluation.json").open("x") as f: json.dump(result,f,indent=2);f.write("\n")
