import argparse
import json
import sys
import types
from pathlib import Path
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


def test_exhausted_retries_carry_a_public_category_and_status(monkeypatch):
    monkeypatch.setenv("CAPEVAL_API_MAX_RETRIES", "2")
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)
    monkeypatch.setattr(judge.requests, "post", lambda *a, **k: response(408))
    with pytest.raises(judge.ApiError) as raised:
        judge.request_judgment("u", {}, "s", "p", 8)
    receipt = judge.public_error(raised.value)
    assert receipt == {
        "category": "http_retries_exhausted",
        "http_status": 408,
        "error_class": "ApiError",
    }
    assert "Timeout" in str(raised.value) and "Timeout" not in json.dumps(receipt)

    def drop(*args, **kwargs):
        raise judge.requests.ConnectionError("reset by https://key@example.invalid")

    monkeypatch.setattr(judge.requests, "post", drop)
    with pytest.raises(judge.ApiError) as raised:
        judge.request_judgment("u", {}, "s", "p", 8)
    assert judge.public_error(raised.value) == {
        "category": "transport_retries_exhausted",
        "http_status": None,
        "error_class": "ApiError",
        "cause_class": "ConnectionError",
    }


# --- fault injection: partial failure, then a rerun judges only the missing images -----

SECRET = "sk-secret-key"


def verdict(*args, **kwargs):
    body = {"gt_verdicts": [{"item_index": 0, "verdict": "yes", "reasoning": "seen"}]}
    return response(200, {"choices": [{"message": {"content": json.dumps(body)}}], "model": "m"})


@pytest.fixture
def capeval(tmp_path, monkeypatch):
    """A four-image CAPEval stand-in; returns the output dir and the judged captions."""
    units = [
        {
            "image_id": f"img-{i}",
            "model_id": "arm",
            "caption": f"caption-{i}",
            "checklist_items": ["item"],
            "image_path": f"{i}.jpg",
            "absolute_image_path": f"/data/{i}.jpg",
            "domain": "d",
        }
        for i in range(4)
    ]
    out = tmp_path / "pass-1"

    def prepare(args):
        prepared = "".join(json.dumps(unit) + "\n" for unit in units)
        (Path(args.output_dir) / "prepared.jsonl").write_text(prepared)

    modules = {
        "capeval.metrics.aggregate": {"cmd_metrics": lambda args: None},
        "capeval.metrics.report": {"cmd_report": lambda args: None},
        "capeval.score.prepare": {"cmd_prepare": prepare},
        "capeval.score.evaluate": {
            "build_single_pass_user_prompt": lambda caption, items: caption,
            "normalize_verdict_list": lambda verdicts: (1, 0, 0),
            "parse_single_pass_json": lambda raw, n: (
                {"verdicts": ["yes"], "reasonings": ["seen"]},
                None,
            ),
        },
        "capeval.score.io": {
            "SINGLE_PASS_SYSTEM": "system",
            "iter_jsonl": lambda p: (json.loads(line) for line in open(p) if line.strip()),
        },
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
    for name in ("AZURE_OPENAI_API_VERSION", "AZURE_OPENAI_DEPLOYMENT"):
        monkeypatch.setenv(name, "test")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("CAPEVAL_API_MAX_RETRIES", "2")
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)
    args = argparse.Namespace(
        benchmark_root=tmp_path,
        captions=tmp_path / "captions.json",
        model_name="arm",
        output_dir=out,
        judge_model="test",
        workers=2,
        max_completion_tokens=8,
        output_retries=2,
        limit=4,
    )
    monkeypatch.setattr(judge, "parse_args", lambda: args)
    calls: list[str] = []

    def judge_with(failing: set[str]):
        def post(url, headers, json, timeout):
            caption = json["messages"][1]["content"]
            calls.append(caption)
            return response(408) if caption in failing else verdict()

        monkeypatch.setattr(judge.requests, "post", post)

    return out, calls, judge_with


def test_a_partial_failure_keeps_its_successes_and_a_rerun_judges_only_the_rest(capeval):
    out, calls, judge_with = capeval
    judge_with({"caption-1", "caption-3"})
    with pytest.raises(RuntimeError, match="2 image"):
        judge.main()
    kept = (out / "evaluate.jsonl").read_bytes()
    assert sorted(json.loads(line)["image_id"] for line in kept.splitlines()) == [
        "img-0",
        "img-2",
    ]
    receipt = json.loads((out / "judge_errors.json").read_text())
    assert receipt["failed"] == 2 and receipt["counts"] == {"http_retries_exhausted 408": 2}
    assert [f["image_id"] for f in receipt["failures"]] == ["img-1", "img-3"]
    text = (out / "judge_errors.json").read_text()
    assert SECRET not in text and "caption-" not in text and "Timeout" not in text
    assert not (out / "judge_metadata.json").exists()

    calls.clear()
    judge_with(set())
    judge.main()
    assert sorted(calls) == ["caption-1", "caption-3"]
    data = (out / "evaluate.jsonl").read_bytes()
    assert data.startswith(kept) and len(data.splitlines()) == 4
    assert json.loads((out / "judge_errors.json").read_text())["failed"] == 0
    assert json.loads((out / "judge_metadata.json").read_text())["num_images"] == 4

    # A finished pass is left alone: no request, no rewritten output.
    calls.clear()
    before = {name: (out / name).read_bytes() for name in ("judge_metadata.json", "verdicts.jsonl")}
    judge.main()
    assert calls == []
    assert before == {name: (out / name).read_bytes() for name in before}


def test_a_record_cut_off_by_a_killed_job_is_judged_again(capeval):
    out, calls, judge_with = capeval
    judge_with({"caption-2", "caption-3"})
    with pytest.raises(RuntimeError):
        judge.main()
    kept = (out / "evaluate.jsonl").read_bytes()
    with (out / "evaluate.jsonl").open("ab") as sink:
        sink.write(b'{"image_id": "img-2", "status": "o')
    calls.clear()
    judge_with(set())
    judge.main()
    assert sorted(calls) == ["caption-2", "caption-3"]
    data = (out / "evaluate.jsonl").read_bytes()
    assert data.startswith(kept) and len(data.splitlines()) == 4


def test_a_changed_caption_refuses_to_mix_with_kept_records(capeval):
    out, calls, judge_with = capeval
    judge_with({"caption-3"})
    with pytest.raises(RuntimeError):
        judge.main()
    rows = [json.loads(line) for line in (out / "evaluate.jsonl").read_text().splitlines()]
    rows[0]["caption"] = "an older caption"
    stale = "".join(json.dumps(row) + "\n" for row in rows)
    (out / "evaluate.jsonl").write_text(stale)
    calls.clear()
    judge_with(set())
    with pytest.raises(ValueError, match="existing evaluation changed"):
        judge.main()
    assert calls == [] and (out / "evaluate.jsonl").read_text() == stale
