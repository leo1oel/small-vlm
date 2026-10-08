import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from caption_value_role_audit import ValueRoles, gradients, norm
from test_caption_structure import inputs, tiny_model


def test_untied_roles_preserve_forward_and_sum_to_tied_gradient():
    torch.set_num_threads(1)
    model = tiny_model(_attn_implementation="sdpa_xmodal").eval().requires_grad_(False)
    roles = ValueRoles(model)
    for p in roles.build:
        p.requires_grad_(True)
    data = inputs()
    batch = prepare_backbone_batch(model, data["input_ids"], data["attention_mask"], None, data)

    def forward():
        h = run_prepared_backbone(model, batch).last_hidden_state
        # Asymmetric objectives: avoid a norm of RMS-normalized states.
        return h, h[:, -3:, :7].sum(), h[:, :4, 9:13].sum()

    bare, ce, _ = forward()
    tied = gradients(ce, roles.build)
    with roles:
        h, ce, ret = forward()
        torch.testing.assert_close(h, bare, atol=1e-6, rtol=1e-6)
        gs = gradients(ce, roles.build + roles.read, retain_graph=True)
        rs = gradients(ret, roles.build + roles.read)
        n = len(roles.build)
        assert norm(gs[:n]) > 0 and norm(gs[n:]) > 0
        assert norm(rs[:n]) > 0 and norm(rs[n:]) == 0
        for expected, a, b in zip(tied, gs[:n], gs[n:], strict=True):
            torch.testing.assert_close(a + b, expected, atol=2e-5, rtol=1e-5)
        # Perturb only the read copy: image states must be exactly unchanged,
        # while the text states respond. This catches swapping query/key masks.
        with torch.no_grad():
            roles.read[0].add_(torch.randn_like(roles.read[0]) * 0.05)
        changed, _, _ = forward()
        torch.testing.assert_close(changed[:, :4], bare[:, :4], atol=0, rtol=0)
        assert not torch.allclose(changed[:, 4:], bare[:, 4:])
    torch.testing.assert_close(forward()[0], bare, atol=0, rtol=0)
    assert not roles.handles and not roles.cache
