# Makefile for easy development workflows.
# See docs/development.md for docs.
# Note GitHub Actions call uv directly, not this Makefile.

.DEFAULT_GOAL := default

.PHONY: default install lint test upgrade build clean

default: install lint test

# --frozen: sync strictly from the committed uv.lock. A non-frozen sync re-validates
# every lock source — including the opt-in editable lmms-eval path (`eval` group) — and
# hard-fails ("Distribution not found") off-cluster where that clone is absent. See
# docs/installation.md / pyproject.toml. `make upgrade` re-resolves the lock (`--upgrade`
# conflicts with `--frozen`), so it can only run where the lmms-eval clone exists.
install:
	uv sync --all-extras --dev --frozen
	-uv pip install flash-attn --no-build-isolation  # optional: hub kernels are the fallback

lint:
	uv run python devtools/lint.py

test:
	uv run pytest

upgrade:
	uv sync --upgrade --all-extras --dev
	-uv pip install flash-attn --no-build-isolation  # optional: hub kernels are the fallback

build:
	uv build

clean:
	-rm -rf dist/
	-rm -rf *.egg-info/
	-rm -rf .pytest_cache/
	-rm -rf .mypy_cache/
	-rm -rf .venv/
	-find . -type d -name "__pycache__" -exec rm -rf {} +
