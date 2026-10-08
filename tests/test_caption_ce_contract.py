"""Independent shifted-CE and gradient reference for the routed native path."""

import pytest
import torch
import torch.nn.functional as F
from test_caption_structure import inputs, tiny_model


@pytest.mark.parametrize("separated", [False, True])
def test_caption_chunked_ce_matches_explicit_targets_and_gradients(separated):
    model = tiny_model(
        loss_chunk_size=2,
        source_conditional_separate_sources=separated,
    ).train()
    batch = inputs()
    # Four image rows followed by six caption tokens, including EOS.
    # The final image row predicts token10; text token21 predicts EOS63.
    targets = torch.tensor([10, 11, 4, 20, 21, 63])
    reference_batch = {k: v for k, v in batch.items() if k != "labels"}
    logits = model(**reference_batch).logits
    assert logits.shape[1] == 10
    reference = F.cross_entropy(logits[0, 3:9].float(), targets)
    actual = model(**batch).loss
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)
    parameters = [p for p in model.parameters() if p.requires_grad]
    expected_grads = torch.autograd.grad(reference, parameters, allow_unused=True)
    actual_grads = torch.autograd.grad(actual, parameters, allow_unused=True)
    for expected, observed in zip(expected_grads, actual_grads, strict=True):
        assert (expected is None) == (observed is None)
        if expected is not None:
            torch.testing.assert_close(observed, expected, atol=2e-6, rtol=2e-5)
