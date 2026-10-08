from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vlm.models.final_token_distill import (
    compute_final_token_distill,
    final_token_kl_sum,
)
from vlm.train.vlm_trainer import reduce_counted_components
from vlm.vlm import attach_final_token_teacher


def test_chunked_final_kl_matches_dense_loss_and_gradients():
    torch.manual_seed(51)
    s = torch.randn(7, 5, requires_grad=True)
    direct = s.detach().clone().requires_grad_(True)
    t = torch.randn(7, 5, requires_grad=True)
    sh, th = nn.Linear(5, 13), nn.Linear(5, 13)
    actual = final_token_kl_sum(s, t, sh, th, 3)
    with torch.no_grad():
        tp = th(t).log_softmax(-1)
    expected = (tp.exp() * (tp - sh(direct).log_softmax(-1))).sum()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    grad = sh.weight.grad.clone()
    sh.zero_grad()
    expected.backward()
    torch.testing.assert_close(s.grad, direct.grad)
    torch.testing.assert_close(grad, sh.weight.grad)
    assert t.grad is None and th.weight.grad is None


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = nn.Linear(4, 8)
        self.config = SimpleNamespace(
            conversation_version="plain",
            ignore_index=-100,
            vision_config=SimpleNamespace(hf_name="google/siglip2-so400m-patch16-naflex"),
        )
        self.model = SimpleNamespace(vision_model=object())


def test_teacher_frozen_off_tree_and_disabled_does_not_load(monkeypatch):
    t = Teacher()
    p = SimpleNamespace(tokenizer=SimpleNamespace(get_vocab=lambda: {"a": 0}))
    calls = []

    def load(*args, **kwargs):
        calls.append(args)
        return t, p, {}

    monkeypatch.setattr("vlm.inference.eval.load_model", load)
    s = nn.Module()
    s.lm_head = nn.Linear(4, 8)
    s.model = SimpleNamespace(vision_model=None)
    s.config = SimpleNamespace(
        final_token_distill=False,
        final_token_distill_weight=1,
        final_token_teacher_checkpoint="teacher",
        final_token_loss_chunk_size=2,
        loss_chunk_size=2,
        conversation_version="plain",
        ignore_index=-100,
    )
    before = set(s.state_dict())
    attach_final_token_teacher(s, p)
    assert not calls
    s.config.final_token_distill = True
    attach_final_token_teacher(s, p)
    s.train()
    assert set(s.state_dict()) == before and not t.training
    assert all(not v.requires_grad for v in t.parameters())
    p.tokenizer.get_vocab = lambda: {"wrong": 1}
    # Loader's processor is the same fake object; use a distinct student map.
    wrong = SimpleNamespace(tokenizer=SimpleNamespace(get_vocab=lambda: {"a": 0}))
    with pytest.raises(ValueError, match="token IDs"):
        attach_final_token_teacher(s, wrong)


def test_real_teacher_pass_aligns_different_prefixes_and_excludes_eos():
    t = Teacher().eval().requires_grad_(False)
    calls = []
    teacher_hidden = torch.randn(1, 4, 4)
    teacher_labels = torch.tensor([[-100, 2, 3, 7]])

    def encode(patches, mask, shapes):
        calls.append("encode")
        torch.testing.assert_close(patches, torch.ones(1, 2, 12))
        assert shapes.tolist() == [[1, 2]] and mask.all()
        return [], None

    t.encode_images = encode
    t.prepare_inputs_labels_for_multimodal = lambda *a, **kw: (
        None,
        None,
        torch.ones(1, 4),
        None,
        teacher_hidden,
        teacher_labels,
        torch.tensor([[0, -1, -1, -1]]),
        None,
        None,
    )
    t.model = lambda **kw: SimpleNamespace(last_hidden_state=teacher_hidden)
    s = SimpleNamespace(
        _final_token_teacher=[t],
        lm_head=nn.Linear(4, 8),
        config=SimpleNamespace(ignore_index=-100, eos_token_id=7, final_token_loss_chunk_size=1),
    )
    hidden = torch.randn(1, 5, 4, requires_grad=True)
    labels = torch.tensor([[-100, -100, 2, 3, 7]])
    loss, metrics = compute_final_token_distill(
        s,
        hidden,
        labels,
        torch.tensor([[0, 0, -1, -1, -1]]),
        dict(
            images=[torch.ones(2, 12)],
            image_position_ids=[torch.tensor([[0, 0], [1, 0]])],
            input_ids=torch.tensor([[-200, 2, 3, 7]]),
            labels=teacher_labels,
            attention_mask=torch.ones(1, 4),
            position_ids=None,
        ),
    )
    expected = (
        final_token_kl_sum(hidden[0, 1:3], teacher_hidden[0, :2], s.lm_head, t.lm_head, 2) / 2
    )
    torch.testing.assert_close(loss, expected)
    assert calls == ["encode"] and metrics["final_token_valid_tokens"] == 2
    loss.backward()
    assert hidden.grad[0, 1:3].abs().sum() > 0
    assert hidden.grad[0, 3:].abs().sum() == 0
    assert all(p.grad is None for p in t.parameters())


def test_metrics_use_content_token_denominator():
    out = reduce_counted_components(
        {
            "final_token_kl_sum": torch.tensor(9.0),
            "final_token_valid_tokens": torch.tensor(3.0),
            "final_token_finite": torch.tensor(1.0),
        },
        world_size=1,
    )
    assert out["final_token_kl"] == 3 and out["final_token_valid_tokens"] == 3
