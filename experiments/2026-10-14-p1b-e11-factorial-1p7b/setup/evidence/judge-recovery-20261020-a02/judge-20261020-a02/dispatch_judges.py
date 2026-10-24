"""Finite release of the five approved three-pass judges, after verified captions."""
import math
import time
import traceback
from submit_helper import *

RECOVERY = ROOT / "setup" / ID / "recovery-20261020-a02"
ARMS = ["n-none", "n-dist", "x-none", "x-dist", "x-sig"]


def parent(arm):
    base, suffix = (RECOVERY, "a02") if arm == "x-dist" else (OLD, "a01")
    name = f"{arm}-s42-22667-captions-{suffix}"
    work = base / "jobs" / name / "worker"
    path = work / "completion.json"
    if not path.exists():
        return None
    completed = read(path)
    if completed["status"] != "passed":
        return {"blocked": True, "completion": str(path), "sha256": sha(path)}
    assert completed["exit_code"] == completed["child_exit_code"] == 0 and completed["head"] == HEAD
    config = read(base / "configs" / (name + ".json"))
    output = Path(config["output"])
    outputs = read(work / "outputs.json")
    assert outputs["status"] == "passed" and outputs["kind"] == "captions" and outputs["step"] == 22667
    for row in outputs["outputs"]:
        p = Path(row["path"])
        assert p.is_relative_to(output) and ".private." not in p.name
        assert p.stat().st_size == row["bytes"] and sha(p) == row["sha256"]
    captions = output / "capeval-captions.json"
    c, m = read(captions), read(output / "capeval-captions.metadata.json")
    assert len(c) == 300 and all(isinstance(v, str) and v.strip() for v in c.values())
    assert m["num_images"] == 300 and m["decoding"]["do_sample"] is False and m["decoding"]["max_new_tokens"] == 2048
    return {"caption_worker": str(work), "caption_completion_sha256": sha(path),
            "caption_outputs_sha256": sha(work / "outputs.json"),
            "captions": str(captions), "captions_sha256": sha(captions)}


def main():
    write(HERE / "judge-dispatch-invoked.json", {"at": at(), "pid": os.getpid(), "planned": 5,
                                               "gpu_jobs": 0, "passes": 3, "automatic_retries": 0})
    freeze()
    for folder in ("configs", "launches", "jobs"):
        (HERE / folder).mkdir()
    shared = read(OLD / "shared-inputs.json")
    assert sha(shared["basic"]["path"]) == shared["basic"]["sha256"]
    dependencies = {"path": str(HERE / "judge-dependencies.json"), "sha256": sha(HERE / "judge-dependencies.json")}
    previous = HERE.parent / "judge-20261020-a01"
    assert (previous / "STOP").is_file() and (previous / "judge-dispatch-error.json").is_file()
    for arm in ("n-none", "n-dist", "x-none", "x-sig"):
        old_worker = previous / "jobs" / (arm + "-s42-judge-a01") / "worker"
        completed = read(old_worker / "completion.json")
        assert completed["status"] == "failed" and completed["phase"] == "judge-three-passes"
        child = list(old_worker.glob("child-error-*.json"))
        assert len(child) == 1 and read(child[0])["error_class"] == "ModuleNotFoundError"
        assert any(f["file"] == "eval_capeval_judge.py" and f["line"] == 194 for f in read(child[0])["frames"])
        original_output = ROOT / "runs" / ID / "eval" / (arm + "-s42") / "judge"
        assert original_output.is_dir() and not any(original_output.iterdir())
    assert read(HERE / "offline-preflight.json")["status"] == "passed"
    pending, submitted, blocked = list(ARMS), [], []
    deadline = time.monotonic() + 39600
    while pending:
        freeze()
        assert time.monotonic() < deadline, "caption dependency deadline"
        for row in submitted:
            path = Path(row["control"]) / "worker/completion.json"
            if path.exists() and read(path)["status"] != "passed":
                raise RuntimeError("judge failure stops remaining dependency release")
        for arm in pending[:]:
            proof = parent(arm)
            if proof is None:
                continue
            if proof.get("blocked"):
                blocked.append({"arm": arm, **proof})
                pending.remove(arm)
                continue
            output = ROOT / "runs" / ID / "eval" / (arm + "-s42") / "judge-recovery-a02"
            assert not output.exists(), "do not overwrite or blindly resume existing judge outputs"
            cfg = dict(pr=73, experiment=ID, head=HEAD, repo=str(REPO), kind="judge",
                       arm=arm, seed=42, step=22667, gpus=0, cpus=2,
                       timeout_seconds=21600, output=str(output), basic=shared["basic"], judge_dependencies=dependencies, **proof)
            submitted.append(submit(cfg, arm + "-s42-judge-a02", "judge_worker.py",
                                    gpu=0, cpu=2, memory=8192, seconds=21780))
            pending.remove(arm)
        tmp = HERE / "judge-dispatch-status.tmp"
        tmp.write_text(json.dumps({"at": at(), "submitted": submitted, "pending": pending, "blocked": blocked}, indent=2))
        tmp.replace(HERE / "judge-dispatch-status.json")
        if pending:
            time.sleep(30)
    write(HERE / "judge-dispatch-completion.json", {"at": at(), "status": "blocked" if blocked else "passed",
                                                  "submitted": len(submitted), "blocked": blocked})


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        write(HERE / "judge-dispatch-error.json", {
            "at": at(), "error_class": type(e).__name__,
            "frames": [{"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
                       for f in traceback.extract_tb(e.__traceback__)]})
        raise SystemExit(2)
