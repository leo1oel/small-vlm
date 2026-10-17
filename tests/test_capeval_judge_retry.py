from types import SimpleNamespace

import pytest

import devtools.eval_capeval_judge as judge


def response(status, body=None):
    return SimpleNamespace(
        ok=status == 200,
        status_code=status,
        headers={},
        text="",
        json=lambda: (
            body or {"error": {"code": "Timeout", "message": "The operation was timeout."}}
        ),
    )


@pytest.mark.parametrize("status", [408, 429, 503])
def test_transient_statuses_are_retried(monkeypatch, status):
    replies = [
        response(status),
        response(200, {"choices": [{"message": {"content": "{}"}}], "model": "m"}),
    ]
    monkeypatch.setattr(judge.requests, "post", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)
    assert judge.request_judgment("u", {}, "s", "p", 8) == ("{}", "m")


def test_a_client_error_is_not_retried(monkeypatch):
    replies = [response(400)]
    monkeypatch.setattr(judge.requests, "post", lambda *a, **k: replies.pop(0))
    with pytest.raises(RuntimeError, match=r"failed \(400\)"):
        judge.request_judgment("u", {}, "s", "p", 8)
