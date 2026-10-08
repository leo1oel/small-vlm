"""Execute the actual resume guard without constructing a teacher or data loader."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


def _run_guard(resume, dcvlm, mixture, acknowledgement):
    path = Path(__file__).resolve().parents[1] / "src/vlm/vlm.py"
    tree = ast.parse(path.read_text())
    candidates = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "resume"
        and "VLM_ALLOW_STREAM_RESTART_ON_RESUME" in ast.unparse(node)
    ]
    assert len(candidates) == 1
    # The guard is the first statement after resume selection. Keep its outer
    # condition: a fresh streaming run must not require a resume opt-in.
    block = candidates[0]
    block.body = [block.body[0]]
    env = {
        "resume": resume,
        "is_dcvlm": dcvlm,
        "is_mixture": mixture,
        "os": SimpleNamespace(environ={"VLM_ALLOW_STREAM_RESTART_ON_RESUME": acknowledgement}),
    }
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(path), "exec"), env)


@pytest.mark.parametrize("dcvlm,mixture", [(True, False), (False, True)])
def test_uncheckpointed_stream_resume_needs_explicit_acknowledgement(dcvlm, mixture):
    with pytest.raises(RuntimeError, match="biased replay"):
        _run_guard("checkpoint-100", dcvlm, mixture, "0")
    _run_guard("checkpoint-100", dcvlm, mixture, "1")
    _run_guard(None, dcvlm, mixture, "0")


def test_checkpointed_or_indexed_data_resume_is_unaffected():
    _run_guard("checkpoint-100", False, False, "0")
