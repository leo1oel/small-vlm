"""The non-Qwen preprocess paths tokenize image prompts (audit 3, section 3.13).

The default branch of preprocess, preprocess_gemma, preprocess_mpt and
preprocess_llama_2 called tokenizer_image_token without its required data_args,
so any image sample through those templates raised TypeError.
"""

import pytest
import torch
from transformers import AutoTokenizer

from vlm.data.data_arguments import DataArguments
from vlm.data.dataset import preprocess
from vlm.utils import conversation as conversation_lib


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as error:  # pragma: no cover - no HF cache
        pytest.skip(f"Qwen3 tokenizer unavailable: {error}")


@pytest.mark.parametrize("template", ["v0", "gemma_instruct", "mpt", "llava_llama_2"])
def test_image_prompts_tokenize_through_every_template(tokenizer, template, monkeypatch):
    monkeypatch.setattr(
        conversation_lib, "default_conversation", conversation_lib.conv_templates[template]
    )
    data_args = DataArguments(is_multimodal=True, audio_enabled=False)
    sources = [
        [
            {"from": "human", "value": "<image>\nWhat is shown?"},
            {"from": "gpt", "value": "A red bus on a street."},
        ]
    ]
    out = preprocess(sources, tokenizer, data_args, has_image=True)
    ids = out["input_ids"][0]
    assert int((ids == data_args.image_token_index).sum()) == 1
    assert torch.is_tensor(out["labels"][0]) and out["labels"][0].shape == ids.shape
