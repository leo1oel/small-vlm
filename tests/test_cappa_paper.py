import torch
from test_caption_structure import tiny_model

from vlm.models.xmodal_mask import build_cappa_parallel_mask, build_image_encoder_mask


def test_paper_mask_shift_padding_and_mixed_examples():
    labels = torch.tensor([[-7, -7, -7, 10, 11, 63, -7]]).repeat(2, 1)
    base = build_image_encoder_mask(
        torch.tensor([[1, 1, 1, 1, 1, 1, 0]]).repeat(2, 1),
        torch.tensor([[0, 0, -1, -1, -1, -1, -1]]).repeat(2, 1),
        text_reads_image=True,
    )
    actual = build_cappa_parallel_mask(
        base, labels, torch.tensor([True, False]), ignore_index=-7, full_attention=True
    )
    assert torch.equal(actual[1], base[1])
    assert torch.equal(actual[0, :, :2], base[0, :, :2])
    assert actual[0, 0, 2:5, 2:5].all()  # newline + shifted caption, BOTH directions
    assert actual[0, 0, 2:5, :2].all()
    assert not actual[0, 0, 2:5, 5:].any()  # unused EOS input and padding cannot leak


def test_paper_full_model_no_caption_leak_and_mask_gradient():
    model = tiny_model(
        cappa_parallel_fraction=1.0, cappa_full_attention=True, plain_caption_read_token=True
    ).train()
    ids = torch.tensor([[-200, 2, 10, 11, 12, 63]])
    labels = ids.clone()
    labels[:, :2] = -100
    batch = dict(
        input_ids=ids,
        labels=labels,
        attention_mask=torch.ones_like(ids),
        images=[torch.randn(4, 48)],
        image_position_ids=[torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])],
        use_cache=False,
    )
    first = model(**batch)
    first.loss.backward()
    assert model.cappa_mask_token.grad is not None
    assert model.cappa_mask_token.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    changed = dict(batch, input_ids=torch.tensor([[-200, 3, 30, 31, 32, 62]]))
    second = model(**changed)
    # ALL predictors, including newline predicting first word, independent of
    # real caption input AND the unconsumed terminal input. Image rows unchanged.
    torch.testing.assert_close(first.logits[:, :8], second.logits[:, :8], atol=0, rtol=0)
    mask = model.model.layers[0].self_attn._xmodal_mask
    assert mask[0, 0, 4:8, 4:8].all() and not mask[0, 0, :4, 4:].any()
    model.eval()
    with torch.no_grad():
        active = model(**batch).logits
        model.config.cappa_parallel_fraction = 0
        disabled = model(**batch).logits
    torch.testing.assert_close(active, disabled, atol=0, rtol=0)


def test_paper_checkpoint_gradients_match():
    import copy

    reference = tiny_model(
        cappa_parallel_fraction=1.0, cappa_full_attention=True, plain_caption_read_token=True
    ).train()
    checkpointed = copy.deepcopy(reference)
    checkpointed.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    labels = torch.tensor([[-100, -100, 10, 11, 63]])
    batch = dict(
        input_ids=torch.tensor([[-200, 2, 10, 11, 63]]),
        labels=labels,
        attention_mask=torch.ones_like(labels),
        images=[torch.randn(4, 48)],
        image_position_ids=[torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])],
        use_cache=False,
    )
    expected = reference(**batch).loss
    expected.backward()
    actual = checkpointed(**batch).loss
    actual.backward()
    torch.testing.assert_close(actual, expected)
    for (name, p), (_, q) in zip(
        reference.named_parameters(), checkpointed.named_parameters(), strict=True
    ):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-5, msg=name)
