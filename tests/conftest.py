"""Shared pytest fixtures.

`require_deepspeed` skips a test when DeepSpeed cannot be imported. A few tests
exercise the full checkpoint save/reload + `load_model` path, which transitively
imports DeepSpeed; DeepSpeed's op-builder probes the CUDA toolchain (`nvcc`) at
import time and raises `FileNotFoundError` (NOT `ImportError`, so
`pytest.importorskip` does not catch it) on a CPU-only node with no CUDA install.
Guarding those tests lets the suite still run — and pass — in CPU-only
environments (e.g. the no-mistakes CPU runner) instead of hard-failing on an
environment gap unrelated to the change under test. On a real GPU node with the
CUDA toolchain present the import succeeds and the tests run as before.
"""

import functools

import pytest


@functools.lru_cache(maxsize=1)
def _deepspeed_import_error() -> str | None:
    """Probe whether `import deepspeed` works here; cache the verdict. Returns the
    error string when it fails (any exception — the op-builder raises
    FileNotFoundError, not ImportError), else None."""
    try:
        import deepspeed  # noqa: F401
    except Exception as e:  # noqa: BLE001 - the op-builder can raise FileNotFoundError
        return f"{type(e).__name__}: {e}"
    return None


@pytest.fixture
def require_deepspeed() -> None:
    err = _deepspeed_import_error()
    if err is not None:
        pytest.skip(f"DeepSpeed unavailable in this environment (no CUDA toolchain): {err}")
