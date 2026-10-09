"""Beam search / num_return_sequences must expand generate()'s prefill stashes.

generate() stashes per-row prefill state (mixed 2D MRoPE positions, the 4D
cross-modal mask) at the caller's batch B, but HF repeat-interleaves the
prefill inputs to B * num_beams before the forward that consumes it.
"""

import pytest
import torch
from test_vision_lora import _tiny_vlm_config_kwargs

from vlm.models import get_dynamic_vlm
from vlm.models.modeling_vlm import expand_generation_stash


def _tiny_native_rope_model(mode: str):
    cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    kw = _tiny_vlm_config_kwargs()
    kw.update(
        vocab_size=64,
        eos_token_id=63,
        pad_token_id=0,
        bos_token_id=1,
        native_image_rope=True,
        vision_distill_transplant=False,
        vision_distill_transplant_mrope_section=[2, 1, 1],
        connector_config={"name": "vision_distill_patch", "type": "vision_distill_patch"},
    )
    if mode != "none":
        kw.update(cross_modal_mask_mode=mode, cross_modal_mask_window=[1, 2])
    torch.manual_seed(0)
    config = config_cls(**kw)
    if mode != "none":
        config._attn_implementation = "sdpa_xmodal"
    return cls(config).eval()


def _batch():
    coords = torch.tensor([[x, y] for y in range(2) for x in range(3)])
    torch.manual_seed(1)
    images = [torch.rand(6, 48), torch.rand(6, 48)]
    ids = torch.tensor([[0, 0, 5, -200, 10, 11], [7, 8, 5, -200, 10, 11]])
    attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    return ids, attention_mask, images, [coords, coords]


def test_expand_generation_stash_repeat_interleaves_rows():
    stash = torch.arange(6).view(3, 2, 1)
    expanded = expand_generation_stash(stash, 4, batch_dim=1)
    assert expanded[:, :, 0].tolist() == [[0, 0, 1, 1], [2, 2, 3, 3], [4, 4, 5, 5]]
    assert expand_generation_stash(stash, 2, batch_dim=1) is stash
    with pytest.raises(ValueError):
        expand_generation_stash(stash, 3, batch_dim=1)


@pytest.mark.parametrize("mode", ["none", "image_encoder"])
def test_beam_search_matches_per_row_beam_search(mode):
    model = _tiny_native_rope_model(mode)
    ids, attention_mask, images, coords = _batch()
    kwargs = dict(max_new_tokens=4, do_sample=False, num_beams=2, num_return_sequences=2)
    with torch.no_grad():
        batched = model.generate(
            ids, attention_mask=attention_mask, images=images, image_position_ids=coords, **kwargs
        )
        assert batched.shape[0] == 4
        for row in range(2):
            keep = attention_mask[row].bool()
            single = model.generate(
                ids[row : row + 1, keep],
                attention_mask=attention_mask[row : row + 1, keep],
                images=[images[row]],
                image_position_ids=[coords[row]],
                **kwargs,
            )
            got = batched[2 * row : 2 * row + 2, -single.shape[1] :]
            assert torch.equal(got, single), (row, got.tolist(), single.tolist())
