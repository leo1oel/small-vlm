#!/usr/bin/env python3
"""Record torchrun-provided rank identity, then execute the unchanged facts program."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import socket
import sys

import torch

core = Path(os.environ["REPO"]) / "devtools/campaign_preflight.py"
if hashlib.sha256(core.read_bytes()).hexdigest() != "1f783f1c3142575da4699c7aa10f2f55c22e732b3141a0f874201a5fa5578e1c":
    raise RuntimeError("approved preflight program changed")
rank, world, local_rank, local_world = (int(os.environ[key]) for key in
                                      ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"))
node = int(os.environ["ARNOLD_ID"])
if world != 16 or local_world != 8 or rank != node * 8 + local_rank or not 0 <= local_rank < 8:
    raise RuntimeError("torchrun did not establish the exact native two-by-eight ranks")
props = torch.cuda.get_device_properties(local_rank)
record = {"job_id": os.environ["VLM_JOB_ID"], "rank": rank, "world_size": world,
          "local_rank": local_rank, "local_world_size": local_world, "native_node_rank": node,
          "host": socket.gethostname(), "gpu_uuid": str(getattr(props, "uuid", "")),
          "gpu_name": props.name, "gpu_memory_bytes": props.total_memory}
out = Path(os.environ["PREFLIGHT_OUT"])
with (out / "native-ranks" / f"rank-{rank}.json").open("x") as handle:
    json.dump(record, handle, sort_keys=True)
    handle.write("\n")
sys.argv = [str(core), "facts", str(out)]
runpy.run_path(str(core), run_name="__main__")
