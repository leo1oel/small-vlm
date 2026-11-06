"""Opt-in export of numeric training metrics, one JSON line per training log.

`train_campaign.py` calls it on rank zero when `VLM_PUBLIC_TRAIN_METRICS=1`;
SMA-60's formal runs used it.
"""

import json
import math
import os
import re

_PUBLIC_KEYS = re.compile(
    r"^(loss|grad_norm|learning_rate|epoch|step|num_input_tokens_seen|peak_memory_allocated_gib|step_time_s|samples_seen(_session)?|total_flos|train_runtime|train_tokens_per_second|tflops_per_gpu|caption_[a-z_]+|route_[a-z_0-9]+)$"
)


def emit_public_training_metrics(state):
    if os.environ.get("VLM_PUBLIC_TRAIN_METRICS") != "1" or not state.log_history:
        return
    row = state.log_history[-1]
    if "loss" not in row or "step" not in row:
        return
    numeric = {}
    nonfinite = []
    for key, value in row.items():
        if not isinstance(key, str) or not _PUBLIC_KEYS.fullmatch(key):
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError("public training metric must be numeric: " + key)
        if not math.isfinite(value):
            nonfinite.append(key)
            value = str(value)
        numeric[key] = value
    payload = dict(schema=1, metrics=numeric, nonfinite_fields=nonfinite)
    print(
        "svlm-public-training-metrics: "
        + json.dumps(payload, allow_nan=False, separators=(",", ":")),
        flush=True,
    )
