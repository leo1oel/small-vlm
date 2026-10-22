"""Restore only the pinned Stage-1 structure manifest; never edit checkpoints."""
import hashlib
import json
import os
from pathlib import Path

RECORDED = Path("/tmp/small-vlm-resident-inputs-a02/checkpoints/campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise-qwen3-1.7b/checkpoint-12520")
DIGEST = "e92bf3d7aa0b65a2f185afcc7dbf7724c9860a66d690dd41b0f54af2c53f49ba"


def install(checkpoint, staged, target=RECORDED):
    config = json.loads((Path(checkpoint) / "config.json").read_text())
    assert config["vision_config"]["armc_checkpoint"] == str(RECORDED)
    source = Path(staged) / "vision_distill_config.json"
    data = source.read_bytes()
    assert len(data) == 2994 and hashlib.sha256(data).hexdigest() == DIGEST
    manifest = json.loads(data)
    assert manifest["source"] == "Qwen/Qwen3-1.7B"
    assert manifest["source_revision"] == "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    assert manifest["num_source_layers"] == 28 and manifest["arm"] == "E"
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    dest = target / source.name
    existed = dest.exists() or dest.is_symlink()
    if existed:
        assert dest.read_bytes() == data, "conflicting Stage-1 manifest"
    else:
        # Symlink publication is atomic. The caller holds the node staging lock.
        dest.symlink_to(source)
    assert dest.read_bytes() == data
    return {"path": str(dest), "sha256": DIGEST, "bytes": len(data),
            "already_present": existed, "checkpoint_config_changed": False,
            "stage1_weights_loaded": False}
