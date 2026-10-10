"""A long plain caption must keep its EOS once image rows are spliced in.

preprocess_plain reserves EOS against the tokenizer limit, but the model
truncates to that same limit only after the <image> sentinel expands into its
patch rows, which used to cut the supervised EOS off long captions.
"""

import pytest
import torch

from vlm.data.data_arguments import DataArguments
from vlm.data.dataset import preprocess, reserve_plain_eos_after_splice
from vlm.data.energon_dataset import effective_sample_length
from vlm.utils import conversation as conversation_lib

transformers = pytest.importorskip("transformers")


@pytest.fixture
def tokenizer():
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as error:  # pragma: no cover - no HF cache
        pytest.skip(f"Qwen3 tokenizer unavailable: {error}")
    tok.model_max_length = 64
    return tok


def _sample(tokenizer, data_args, caption, rows):
    sources = [[{"from": "human", "value": "<image>"}, {"from": "gpt", "value": caption}]]
    out = preprocess(sources, tokenizer, data_args, has_image=True)
    image = (torch.zeros(rows, 768), torch.zeros(rows, 2, dtype=torch.long), (16, 16), "image")
    return dict(input_ids=out["input_ids"][0], labels=out["labels"][0], image=[image])


@pytest.mark.parametrize("words", [5, 200])
def test_spliced_plain_caption_keeps_eos(monkeypatch, tokenizer, words):
    monkeypatch.setattr(
        conversation_lib, "default_conversation", conversation_lib.conv_templates["plain"]
    )
    data_args = DataArguments(plain_caption_terminal="eos")
    sample = _sample(tokenizer, data_args, " ".join(["word"] * words), rows=40)
    before = sample["input_ids"].clone()
    reserve_plain_eos_after_splice(sample, data_args, tokenizer)

    spliced = effective_sample_length(sample, data_args)
    assert spliced <= tokenizer.model_max_length
    assert int(sample["input_ids"][-1]) == tokenizer.eos_token_id
    assert int(sample["labels"][-1]) == tokenizer.eos_token_id
    assert sample["input_ids"].shape == sample["labels"].shape
    if words == 5:
        assert torch.equal(sample["input_ids"], before)
    else:
        assert spliced == tokenizer.model_max_length
        torch.testing.assert_close(sample["input_ids"][:-1], before[: spliced - 40])


def test_reservation_leaves_other_templates_and_media_only_overflow(monkeypatch, tokenizer):
    data_args = DataArguments(plain_caption_terminal="eos")
    monkeypatch.setattr(
        conversation_lib, "default_conversation", conversation_lib.conv_templates["plain"]
    )
    media_only = _sample(tokenizer, data_args, "a cat", rows=80)
    ids = media_only["input_ids"].clone()
    reserve_plain_eos_after_splice(media_only, data_args, tokenizer)
    assert torch.equal(media_only["input_ids"], ids)

    newline_args = DataArguments(plain_caption_terminal="newline")
    newline = _sample(tokenizer, newline_args, " ".join(["word"] * 200), rows=40)
    ids = newline["input_ids"].clone()
    reserve_plain_eos_after_splice(newline, newline_args, tokenizer)
    assert torch.equal(newline["input_ids"], ids)
