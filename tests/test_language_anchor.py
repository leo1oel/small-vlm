import json

import pytest
import torch
from torch import nn

from vlm.data.data_arguments import DataArguments
from vlm.data.energon_dataset import (
    apply_caption_token_override,
    caption_target_key,
    concise_caption,
    load_caption_token_overrides,
    messages_to_conversations,
)
from vlm.models import get_dynamic_vlm
from vlm.models.modeling_vlm import (
    language_anchor_caption_tokens,
    language_anchor_depth_indices,
    language_anchor_layer_objective,
)
from vlm.train.set_trainable import apply_text_reader_only


def test_language_anchor_loss_is_installed_on_dynamic_causal_class():
    model_class, _ = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    assert model_class.compute_language_anchor_loss is not None


def test_language_anchor_depth_mapping_is_uniform_and_scale_free():
    assert language_anchor_depth_indices(4, 4) == [1, 2, 3, 4]
    assert language_anchor_depth_indices(2, 4) == [2, 4]
    assert language_anchor_depth_indices(4, 2) == [1, 1, 2, 2]


def test_text_reader_only_trains_all_text_ffns_and_freezes_visual_siblings():
    class RoutedMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(4, 8)
            self.mlp_visual = nn.Linear(4, 8)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Linear(4, 4)
            self.mlp = RoutedMLP()

    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([Layer(), Layer()])
    model.lm_head = nn.Linear(4, 4)

    apply_text_reader_only(model)

    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable == {
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.gate_proj.bias",
        "model.layers.1.mlp.gate_proj.weight",
        "model.layers.1.mlp.gate_proj.bias",
    }


def test_language_anchor_caption_tokens_drop_ignored_and_special_ids():
    labels = torch.tensor(
        [
            [-100, 90, 4, 5, 91, -100],
            [-100, 6, 7, 8, 9, 10],
            [-100, 90, 91, -100, -100, -100],
        ]
    )
    token_ids, mask = language_anchor_caption_tokens(
        labels,
        ignore_index=-100,
        vocab_size=100,
        excluded_token_ids={90, 91},
        max_tokens=3,
    )
    assert token_ids.tolist() == [[4, 5, 0], [6, 7, 8], [0, 0, 0]]
    assert mask.tolist() == [
        [True, True, False],
        [True, True, True],
        [False, False, False],
    ]


def test_language_anchor_paired_sets_beat_permuted_and_backpropagate():
    image_states = torch.tensor(
        [
            [[1.0, 0.0, 0.0], [0.8, 0.2, 0.0]],
            [[0.0, 1.0, 0.0], [0.2, 0.8, 0.0]],
        ],
        requires_grad=True,
    )
    text_states = torch.tensor(
        [
            [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]],
            [[0.0, 1.0, 0.0], [0.1, 0.9, 0.0]],
        ]
    )
    mask = torch.ones((2, 2), dtype=torch.bool)
    paired_loss, paired = language_anchor_layer_objective(
        image_states,
        mask,
        text_states,
        mask,
        temperature=0.07,
    )
    permuted_loss, permuted = language_anchor_layer_objective(
        image_states,
        mask,
        text_states.flip(0),
        mask,
        temperature=0.07,
    )
    assert paired_loss < permuted_loss
    assert paired["retrieval_accuracy"].item() == 1.0
    assert permuted["retrieval_accuracy"].item() == 0.0
    assert paired["positive_cosine"] > paired["negative_cosine"]
    paired_loss.backward()
    assert image_states.grad is not None
    assert torch.isfinite(image_states.grad).all()
    assert image_states.grad.abs().sum() > 0


def test_concise_caption_mode_is_opt_in_and_only_changes_assistant_text():
    messages = [
        {"role": "user", "content": "Describe this image carefully."},
        {
            "role": "assistant",
            "content": "A brown dog runs through green grass. Mountains appear far behind it.",
        },
    ]
    full = messages_to_conversations(messages, DataArguments())
    concise = messages_to_conversations(
        messages,
        DataArguments(caption_text_mode="first_sentence", caption_max_words=5),
    )
    assert full[0]["value"] == concise[0]["value"]
    assert full[1]["value"] == messages[1]["content"]
    assert concise[1]["value"] == "A brown dog runs through."


@pytest.mark.parametrize(
    "caption,first",
    [
        (
            "A Getty Images sports photograph shows U.S. forward Alex Morgan. She runs.",
            "A Getty Images sports photograph shows U.S. forward Alex Morgan.",
        ),
        ("A church in St. Louis at dusk. Cars pass.", "A church in St. Louis at dusk."),
        ("Team A vs. Team B on a field. Fans cheer.", "Team A vs. Team B on a field."),
        ("A mural of John F. Kennedy. People walk by.", "A mural of John F. Kennedy."),
        ("Is this a cat? It sleeps.", "Is this a cat?"),
        ("A logo of Acme Co. on a truck.", "A logo of Acme Co. on a truck."),
        ("Price is 3.5 dollars today. Cheap.", "Price is 3.5 dollars today."),
        ("J. R. R. Tolkien sits at a desk. He smokes.", "J. R. R. Tolkien sits at a desk."),
        ("Cups, plates, etc. on a table. It is noon.", "Cups, plates, etc. on a table."),
    ],
)
def test_concise_caption_does_not_end_a_sentence_at_an_abbreviation(caption, first):
    assert concise_caption(caption, max_words=64) == first


@pytest.mark.parametrize(
    "caption,first",
    [
        ("A jar of vitamin C. A spoon lies beside it.", "A jar of vitamin C."),
        ("A poster reads WORLD WAR I. Below it, a map.", "A poster reads WORLD WAR I."),
        ("A tile shows the letter A. The rest is blank.", "A tile shows the letter A."),
        ("Cups, plates, etc. The table is wooden.", "Cups, plates, etc."),
        ('A sign says "OPEN." The door is ajar.', 'A sign says "OPEN."'),
        ("A sign says \u201cOPEN.\u201d The door is ajar.", "A sign says \u201cOPEN.\u201d"),
    ],
)
def test_concise_caption_ends_at_a_capital_letter_etc_or_a_quoted_period(caption, first):
    """e435cb7 still merged these sentences (audit 3, section 3.13)."""
    assert concise_caption(caption, max_words=64) == first


def test_caption_token_override_preserves_prompt_and_uses_exact_generated_ids():
    input_ids = torch.tensor([-200, 198, 10, 11, 12])
    labels = torch.tensor([-100, -100, 10, 11, 12])
    overridden_ids, overridden_labels = apply_caption_token_override(
        input_ids, labels, [41, 42, 198]
    )
    assert overridden_ids.tolist() == [-200, 198, 41, 42, 198]
    assert overridden_labels.tolist() == [-100, -100, 41, 42, 198]
    assert caption_target_key(labels) != caption_target_key(overridden_labels)


def test_caption_token_override_snapshot_rejects_conflicting_duplicates(tmp_path):
    snapshot = tmp_path / "snapshot.jsonl"
    snapshot.write_text(
        "\n".join(
            [
                json.dumps({"target_key": "same", "token_ids": [1, 2]}),
                json.dumps({"target_key": "same", "token_ids": [1, 3]}),
            ]
        )
    )
    with pytest.raises(ValueError, match="conflicting snapshots"):
        load_caption_token_overrides(str(snapshot))


def test_caption_token_override_snapshot_indexes_sample_id_and_target(tmp_path):
    snapshot = tmp_path / "snapshot.jsonl"
    snapshot.write_text(
        json.dumps(
            {
                "sample_id": "000123",
                "target_key": "caption-image-hash",
                "token_ids": [41, 42],
            }
        )
    )
    loaded = load_caption_token_overrides(str(snapshot))
    assert loaded == {
        "id:000123": [41, 42],
        "target:caption-image-hash": [41, 42],
    }
