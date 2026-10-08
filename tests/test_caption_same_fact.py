from types import SimpleNamespace

import caption_same_fact_diagnostic as diagnostic
import pytest
import torch


@pytest.mark.parametrize("failure", [None, "terminal", "prefix"])
def test_explicit_prefix_keeps_text_and_removes_only_eos(monkeypatch, failure):
    class Tokenizer:
        eos_token_id = 99

        def __call__(self, text, **kwargs):
            assert text == "Question: color?\nAnswer:"
            return {"input_ids": [11, 12]}

    ids = torch.tensor([[-200, 8, 11, 12, 99]])
    labels = torch.tensor([[-100, -100, 11, 12, 99]])
    if failure == "terminal":
        ids[0, -1] = 13
    if failure == "prefix":
        labels[0, 2] = 17
    args = SimpleNamespace(plain_caption_terminal="eos", ignore_index=-100)
    monkeypatch.setattr(diagnostic, "reference_inputs", lambda *a: (ids, labels, args))
    processor = SimpleNamespace(tokenizer=Tokenizer())
    if failure:
        with pytest.raises(ValueError):
            diagnostic.explicit_prefix_ids(None, processor, "Question: color?\nAnswer:")
    else:
        prefix, returned_args = diagnostic.explicit_prefix_ids(
            None, processor, "Question: color?\nAnswer:"
        )
        assert prefix.tolist() == [[-200, 8, 11, 12]]
        assert returned_args is args


@pytest.mark.parametrize("expected_first", [7, 8])
def test_continuation_budget_and_first_token_guard(monkeypatch, expected_first):
    ids = torch.tensor([[-200, 11, 12]])
    monkeypatch.setattr(diagnostic, "explicit_prefix_ids", lambda *a: (ids, None))
    monkeypatch.setattr(diagnostic, "prepare_media_inputs", lambda *a: {"images": "image"})

    def generate(input_ids, **kwargs):
        assert input_ids.tolist() == [[-200, 11, 12]]
        assert kwargs["max_new_tokens"] == 64
        assert kwargs["images"] == "image"
        assert kwargs["do_sample"] is False
        return torch.tensor([[7, 9]])

    processor = SimpleNamespace(
        tokenizer=SimpleNamespace(
            pad_token_id=0, eos_token_id=99, decode=lambda *a, **kw: " white banner"
        )
    )
    model = SimpleNamespace(generate=generate)
    if expected_first != 7:
        with pytest.raises(RuntimeError, match="first token mismatch"):
            diagnostic.continuation(model, processor, None, "prefix", expected_first, 64)
    else:
        result = diagnostic.continuation(model, processor, None, "prefix", expected_first, 64)
        assert result["text"] == " white banner"
        assert result["first_token_verified"]
