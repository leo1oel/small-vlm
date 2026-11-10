# SMA-65 inference-cost recovery a03

This new operational package corrects the offline Hugging Face cache binding used by the direct Python cost runner. It preserves scientific head `16c9545e2cf2d8aaddb06c108df1efe47bf97608`, the five prescribed checkpoint paths and the original inference-cost settings.

The failed a02 completion and public exception identities are required by `prior-failure.json`; all original outputs and frozen files remain unchanged. After bounded SHA-verified local staging, `HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE` and `VLM_HF_HOME` point to the same verified cache. A config-only offline preflight checks all five model configs before the unchanged inference measurement. It never downloads model inputs.

Fresh control: `a12-cost-recovery/jobs/inference-cost-a03`. Fresh output: `runs/2026-11-07-twopass-reader/cost-a03`. One H100, 8 CPUs, 128000 MiB, six-hour outer deadline; no training, new seeds or arms. Only public sanitized receipts may be read. Never replay a consumed submit invocation.
