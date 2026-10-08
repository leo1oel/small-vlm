import torch
import torch.nn.functional as F

from vlm.models.modeling_vlm import (
    counterfactual_gradient_logits,
    replace_image_embeddings,
)


def test_counterfactual_forward_is_exact_real_logits() -> None:
    real = torch.randn(4, 7, requires_grad=True)
    null = torch.randn(4, 7, requires_grad=True)
    image_bearing = torch.tensor([True, False, True, False])

    routed = counterfactual_gradient_logits(real, null, image_bearing, 0.75)

    assert torch.equal(routed, real)


def test_counterfactual_backward_subtracts_null_jacobian_only_for_image_rows() -> None:
    torch.manual_seed(0)
    real_inputs = torch.randn(4, 5)
    null_inputs = torch.randn(4, 5)
    image_bearing = torch.tensor([True, False, True, False])
    targets = torch.tensor([1, 3, 0, 2])
    weight = 0.6

    projection = torch.randn(7, 5, requires_grad=True)
    real_logits = F.linear(real_inputs, projection)
    null_logits = F.linear(null_inputs, projection)
    routed = counterfactual_gradient_logits(real_logits, null_logits, image_bearing, weight)
    loss = F.cross_entropy(routed, targets, reduction="sum")
    actual = torch.autograd.grad(loss, projection)[0]

    # The null branch receives the SAME output error vector as the real-image
    # CE, not CE evaluated at the null logits. This explicitly verifies the
    # intended Jacobian cancellation rather than a difference of two losses.
    real_reference = F.linear(real_inputs, projection)
    reference_loss = F.cross_entropy(real_reference, targets, reduction="sum")
    upstream = torch.autograd.grad(reference_loss, real_reference, retain_graph=True)[0]
    expected_real = torch.autograd.grad(
        real_reference, projection, grad_outputs=upstream, retain_graph=True
    )[0]
    null_reference = F.linear(null_inputs, projection)
    expected_null = torch.autograd.grad(
        null_reference,
        projection,
        grad_outputs=upstream * image_bearing.unsqueeze(-1),
    )[0]

    torch.testing.assert_close(actual, expected_real - weight * expected_null)


def test_replace_image_embeddings_preserves_text_and_routes_feature_gradients() -> None:
    inputs = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    inputs.requires_grad_()
    block_ids = torch.tensor(
        [
            [-1, 0, 0, -1, -1],
            [-1, 1, 1, 1, -1],
        ]
    )
    feature0 = torch.full((2, 3), 100.0, requires_grad=True)
    feature1 = torch.full((4, 3), 200.0, requires_grad=True)

    replaced = replace_image_embeddings(inputs, block_ids, [feature0, feature1])

    text_mask = block_ids.lt(0)
    assert torch.equal(replaced[text_mask], inputs[text_mask])
    assert torch.equal(replaced[block_ids.eq(0)], feature0)
    # Only the three surviving prefix rows are used after splice truncation.
    assert torch.equal(replaced[block_ids.eq(1)], feature1[:3])

    replaced.sum().backward()
    assert torch.equal(inputs.grad[~text_mask], torch.zeros_like(inputs.grad[~text_mask]))
    assert torch.equal(inputs.grad[text_mask], torch.ones_like(inputs.grad[text_mask]))
    assert torch.equal(feature0.grad, torch.ones_like(feature0))
    assert torch.equal(feature1.grad[:3], torch.ones_like(feature1.grad[:3]))
    assert torch.equal(feature1.grad[3], torch.zeros_like(feature1.grad[3]))
