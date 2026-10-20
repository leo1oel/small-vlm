"""CPU/meta structure-only check using the unmodified approved loader."""
import datetime
import hashlib
import json
import pathlib
import sys
import torch
from vlm.models.vision_distill_student import ArmCVisionEncoder
from stage1_dependency import RECORDED, DIGEST

manifest = RECORDED / "vision_distill_config.json"
assert hashlib.sha256(manifest.read_bytes()).hexdigest() == DIGEST
with torch.device("meta"):
    tower = ArmCVisionEncoder.from_stage1_checkpoint(RECORDED, load_weights=False)
assert len(tower.student.model.layers) == 28
assert all(p.device.type == "meta" for p in tower.parameters())
path = pathlib.Path(sys.argv[1])
with path.open("x") as out:
    json.dump({"at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "status": "passed", "layers": 28, "all_parameters_meta": True,
               "manifest_sha256": DIGEST, "stage1_weights_loaded": False,
               "gpu_computation": False}, out, indent=2)
