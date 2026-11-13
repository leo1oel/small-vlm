"""Fetch checkpoint-22667 of both arms from seed's return records, verified by sha256 (README, Results).

  python -I experiments/2026-11-10-p-early-read-arms/fetch_final.py <repo devtools> <dest root>

Reads results/seed-delivery-progress-20261113/<arm>/checkpoints.json and downloads only the
final checkpoint of each arm to <dest root>/<arm>/checkpoint-22667/, skipping files already
there with the recorded sha256. Needs AZURE_SAS_TOKEN (vlm_load_secrets).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])  # repo devtools
from fetch_azure_assets import container_from_env, fetch, sha256_file  # noqa: E402

RECORDS = Path(__file__).resolve().parent / "results/seed-delivery-progress-20261113"
ARMS = ("n-twopass-cut14", "n-twopass-insert14")
FINAL = "checkpoint-22667"

dest_root = Path(sys.argv[2])
container = container_from_env()
for arm in ARMS:
    record = json.loads((RECORDS / arm / "checkpoints.json").read_text())
    dest = dest_root / arm / FINAL
    for name, info in sorted(record["checkpoints"][FINAL]["files"].items()):
        got = fetch(container, info["blob"], dest / name, info["sha256"])
        actual = sha256_file(dest / name)
        assert actual == info["sha256"], (name, actual)
        assert (dest / name).stat().st_size == info["bytes"], name
        print(f"{arm}/{name}: {'downloaded' if got else 'present'} sha256 ok {actual}", flush=True)
print("all verified")
