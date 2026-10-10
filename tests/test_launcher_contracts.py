"""Launcher defaults that comparisons depend on.

The external ARM-E launcher defaulted to 2 GPUs x GA 2 x 12k tokens, so its
baseline saw 25% fewer images than the native 4 x 2 x 8k arms it is compared to.
"""

import re
import subprocess
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "devtools/arm_e_encoder_caption.slurm"


def _defaults(env):
    source = LAUNCHER.read_text()
    block = source[source.index("TOKEN_BUDGET=") : source.index("EXTRA_OVERRIDES=")]
    script = block + 'echo "$TOKEN_BUDGET $GPUS_PER_NODE $GRAD_ACCUM"\n'
    result = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=False
    )
    return result.returncode, result.stdout.split(), result.stderr


def test_external_arm_e_launcher_defaults_to_native_contract():
    assert re.search(r"^#SBATCH --gpus=h200:4$", LAUNCHER.read_text(), re.MULTILINE)
    assert _defaults({})[:2] == (0, ["8000", "4", "2"])
    assert _defaults({"SLURM_GPUS_ON_NODE": "4"})[1] == ["8000", "4", "2"]


@pytest.mark.parametrize("gpus,grad_accum", [("1", "8"), ("2", "4"), ("8", "1")])
def test_other_gpu_counts_keep_eight_microbatches_per_step(gpus, grad_accum):
    code, values, _ = _defaults({"ARME_ENCODER_GPUS_PER_NODE": gpus})
    assert code == 0 and values == ["8000", gpus, grad_accum]
    assert _defaults({"ARME_ENCODER_GPUS_PER_NODE": "3"})[0] == 2
