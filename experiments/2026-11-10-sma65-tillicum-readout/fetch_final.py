"""Fetch only checkpoint-22667 of the two SMA-65 arms, verified by sha256 against the return record."""

import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])  # repo devtools
from fetch_azure_assets import container_from_env, fetch, sha256_file  # noqa: E402

records = Path(sys.argv[2])
dest_root = Path(sys.argv[3])
container = container_from_env()
for run in ("n-twopass-s42", "n-twopass-sep-s42"):
    record = json.loads((records / f"{run}.checkpoints.json").read_text())
    files = record["checkpoints"]["checkpoint-22667"]["files"]
    dest = dest_root / run / "checkpoint-22667"
    for name, info in sorted(files.items()):
        got = fetch(container, info["blob"], dest / name, info["sha256"])
        actual = sha256_file(dest / name)
        assert actual == info["sha256"], (name, actual)
        assert (dest / name).stat().st_size == info["bytes"], name
        print(f"{run}/{name}: {'downloaded' if got else 'present'} sha256 ok {actual}", flush=True)
print("all verified")
