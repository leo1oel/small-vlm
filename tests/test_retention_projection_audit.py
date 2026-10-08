import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))
from retention_projection_audit import project


def test_projection_conflict_and_actual_linear_objectives():
    ce = [torch.tensor([2.0, -3.0]), torch.tensor([1.0])]
    ret = [torch.tensor([1.0, 2.0]), torch.tensor([0.0])]
    result = project(ce, ret)
    torch.testing.assert_close(result[0], torch.tensor([2.8, -1.4]))
    torch.testing.assert_close(result[1], torch.tensor([1.0]))
    assert sum(float((a * b).sum()) for a, b in zip(result, ret, strict=False)) >= -1e-6
    assert sum(float((a * b).sum()) for a, b in zip(result, ce, strict=False)) > 0


def test_projection_preserves_compatible_and_zero_retention():
    ce = [torch.tensor([3.0, -1.0])]
    for ret in ([torch.tensor([1.0, 1.0])], [torch.zeros(2)]):
        torch.testing.assert_close(project(ce, ret)[0], ce[0])
