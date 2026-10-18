"""Public receipts of API failures: what failed and how, never what was said.

An API error message can quote a key, a SAS token, the prompt or the caption, so it
belongs in the job's private log only. A receipt keeps the fields a reviewer needs to
tell a transient failure (408, 429, 5xx, a dropped connection) from a broken request:
a category, the HTTP status, and the exception class names. The CAPEval judge writes
these into `judge_errors.json` and `checkpoint_return.py` prints one on failure, so a
runner can commit them with the results.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Statuses a retry can cure: Azure's per-request timeout, rate limits and server errors.
RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


class ApiError(RuntimeError):
    """An API failure with a public `category` and, for an HTTP reply, its status.

    The message may hold the API's error text and goes only to the private log.
    """

    def __init__(self, message: str, category: str, http_status: int | None = None):
        super().__init__(message)
        self.category = category
        self.http_status = http_status


def http_status(error: BaseException) -> int | None:
    """The HTTP status an exception carries (ours, requests' or the Azure SDK's), if any."""
    for value in (
        getattr(error, "http_status", None),
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        if isinstance(value, int) and 100 <= value <= 599:
            return value
    return None


def public_error(error: BaseException) -> dict[str, Any]:
    """The receipt of one failure: category, HTTP status and class names, no message."""
    status = http_status(error)
    category = getattr(error, "category", None)
    if not isinstance(category, str):
        category = "http_error" if status is not None else "unexpected"
    receipt: dict[str, Any] = {
        "category": category,
        "http_status": status,
        "error_class": type(error).__name__,
    }
    cause = error.__cause__ or error.__context__
    if cause is not None:
        receipt["cause_class"] = type(cause).__name__
    return receipt


def summarize(events: list[dict[str, Any]]) -> dict[str, int]:
    """Counts per category and status, such as {"http_retries_exhausted 408": 2}."""
    counts: dict[str, int] = {}
    for event in events:
        status = event.get("http_status")
        key = event["category"] + (f" {status}" if status is not None else "")
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def write_receipt(path: Path, value: dict[str, Any]) -> None:
    """Write a receipt atomically, so a job killed mid-write leaves the previous one."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
