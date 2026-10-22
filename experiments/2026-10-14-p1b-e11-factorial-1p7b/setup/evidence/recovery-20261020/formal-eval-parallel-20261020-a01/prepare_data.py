"""One-shot CPU materialization of the two approved likelihood datasets."""
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

os.umask(0o077)
sys.dont_write_bytecode = True
ROOT = Path("/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed")
REPO = ROOT.parent / "small-vlm-launch-pr73-approved-a01"
HERE = Path(__file__).resolve().parent
HEAD = "b9cc0fa8649cf1719403fd80a2ed763f488cd7aa"


def at():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(name, value):
    with (HERE / name).open("x") as out:
        json.dump(value, out, indent=2, sort_keys=True)
        out.write("\n")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    write("data-prep-invoked.json", {"at": at(), "pid": os.getpid(), "head": HEAD,
                                   "commands": ["pope", "sugarcrepe"], "gpus": 0})
    assert subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip() == HEAD
    subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD"], check=True)
    os.environ.update(VLM_BENCHMARKS=str(ROOT / "benchmarks"), VLM_HF_HOME=str(ROOT / "hf"),
                      VLM_SCRATCH=str(ROOT), HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    spec = importlib.util.spec_from_file_location("materialize", REPO / "devtools/materialize_eval_sets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = SimpleNamespace(benchmarks=ROOT / "benchmarks")
    results = []
    for command, dirname, count in [("pope", "pope-statements", 9000), ("sugarcrepe", "sugarcrepe", 7511)]:
        start = time.monotonic()
        write(f"data-{command}-start.json", {"at": at(), "command": command})
        try:
            getattr(module, f"cmd_{command}")(args)
            folder = ROOT / "benchmarks" / dirname
            manifest = json.loads((folder / "manifest.json").read_text())
            assert manifest["n_items"] == count and len(manifest["samples"]) == count
            for key, digest in manifest["image_sha256"].items():
                name = key + ".jpg" if command == "pope" else key
                assert sha(folder / "images" / name) == digest
            result = {"at": at(), "status": "passed", "n_items": count,
                      "manifest_sha256": sha(folder / "manifest.json"),
                      "image_count": len(manifest["image_sha256"]),
                      "seconds": time.monotonic() - start}
        except BaseException as exc:
            result = {"at": at(), "status": "failed", "error_class": type(exc).__name__,
                      "http_status": getattr(exc, "code", None), "errno": getattr(exc, "errno", None),
                      "frames": [{"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
                                 for f in traceback.extract_tb(exc.__traceback__)]}
        write(f"data-{command}-completion.json", result)
        results.append(result)
    write("data-prep-completion.json", {"at": at(), "status": "passed" if all(r["status"] == "passed" for r in results) else "failed",
                                       "gpus": 0, "results": results})


if __name__ == "__main__":
    main()
