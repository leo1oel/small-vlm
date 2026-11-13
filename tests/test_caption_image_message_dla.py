"""The image-message DLA decomposes each model's actual forward exactly.

On tiny models of the four structures the experiment scores (N-dist's routed experts under
the image_encoder mask, X-dist's plain causal LM, R-SEP's separate image softmax, and
S-own's two-pass path with the teacher's own norms), the image, sink and text parts of
every layer's attention output must sum to the module's actual output, and the linearized
final norm must turn the residual stream's writes into DLAs that add up to the actual
correct-minus-mean logit gap.
"""

import numpy as np
import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from caption_image_message_dla import (
    FIELDS,
    KIND_CONTENT,
    KIND_EOS,
    KIND_LAST,
    ImageMessageCapture,
    bootstrap_weights,
    caption_queries,
    difference_interval,
    linearized_dla,
    per_image,
    ratio_interval,
    readout_directions,
)
from test_caption_structure import inputs, tiny_model
from test_route_selfdistill import LAYERS, native, own_teacher, reader
from two_pass_split import SecondPassSplit

from vlm.inference.eval import set_self_distill_eval_path

F = {name: i for i, name in enumerate(FIELDS)}


def separate():
    """R-SEP's structure: N-dist plus text reading the image in a softmax of its own,
    written through its own (here nonzero) reader O."""
    return tiny_model(
        source_routed_attention_mode="conditional_image_reader",
        source_conditional_separate_sources=True,
        attn_implementation="sdpa_xmodal",
        num_hidden_layers=LAYERS,
        layer_types=["full_attention"] * LAYERS,
        vision_distill_transplant_num_layers=LAYERS,
        cross_modal_mask_window=[1, LAYERS],
    )


BUILDERS = {
    "n-dist": (native, "single"),
    "x-dist": (reader, "single"),
    "r-sep": (separate, "single"),
    "s-own": (lambda: own_teacher()[1], "two_pass"),
}


def measure(model, path):
    """Run the capture on one tiny sample and record, beside it, every other residual
    write of the pass the text reads (its input embedding and each MLP output)."""
    model.eval()
    set_self_distill_eval_path(model, path)
    data = inputs()
    media = {"images": data["images"], "image_position_ids": data["image_position_ids"]}
    batch = prepare_backbone_batch(
        model, data["input_ids"], data["attention_mask"], data["labels"], media
    )
    queries, targets, kinds = caption_queries(batch, -100)
    capture = ImageMessageCapture(model, similarity_layers=(1, 2))
    writes = {}

    def keep_mlp(index):
        def hook(_module, _args, output):
            writes[f"mlp{index}"] = output[0, queries].float()

        return hook

    def keep_embed(_module, args, kwargs):
        hidden_states = kwargs.get("hidden_states", args[0] if args else None)
        writes["embed"] = hidden_states[0, queries].float()

    layers = model.model.layers
    handles = [layers[0].register_forward_pre_hook(keep_embed, with_kwargs=True)]
    handles += [layer.mlp.register_forward_hook(keep_mlp(i)) for i, layer in enumerate(layers)]
    capture.begin(batch.image_mask[0], queries)
    capture.active = True
    try:
        with torch.no_grad():
            hidden = run_prepared_backbone(model, batch).last_hidden_state[0]
    finally:
        capture.active = False
        for handle in handles:
            handle.remove()
    out = capture.finish(hidden, capture.unembed(), targets)
    capture.close()
    return out, capture, writes, hidden, queries, targets, kinds


@pytest.mark.parametrize("name", BUILDERS)
def test_parts_sum_to_the_actual_attention_and_dlas_to_the_logit_gap(name):
    build, path = BUILDERS[name]
    model = build()
    out, capture, writes, hidden, queries, targets, kinds = measure(model, path)
    assert kinds.tolist() == [KIND_CONTENT] * 3 + [KIND_LAST, KIND_EOS]
    assert out["records"].shape == (len(queries), len(model.model.layers), len(FIELDS))
    # The image + sink + text parts reconstruct each layer's actual attention output.
    assert out["reconstruction_error"].max() < 1e-4
    # The linearized final norm reproduces the pass's normed output and logit gap.
    assert out["norm_error"] < 1e-5 and out["identity_error"] < 1e-4

    # Every write to the residual stream: the input, each attention and each MLP output.
    gain, eps, x = capture.final_gain, capture.final_eps, capture.final_residual
    d_mean, d_logp = readout_directions(
        capture.unembed(), targets, hidden[queries] @ capture.unembed().T
    )
    mlp = torch.stack([writes[f"mlp{i}"] for i in range(len(model.model.layers))])
    total_mean = (
        linearized_dla(writes["embed"], x, gain, eps, d_mean)
        + torch.from_numpy(out["records"][:, :, F["dla_attn"]]).sum(1)
        + linearized_dla(mlp, x, gain, eps, d_mean).sum(0)
    )
    torch.testing.assert_close(total_mean, torch.from_numpy(out["logit_gap"]), atol=1e-4, rtol=1e-4)
    total_logp = (
        linearized_dla(writes["embed"], x, gain, eps, d_logp)
        + torch.from_numpy(out["records"][:, :, F["dla_attn_lp"]]).sum(1)
        + linearized_dla(mlp, x, gain, eps, d_logp).sum(0)
    )
    torch.testing.assert_close(
        total_logp, linearized_dla(x, x, gain, eps, d_logp), atol=1e-4, rtol=1e-4
    )
    # Every scored model reads its image: the image message is nonzero at every text query.
    assert (out["records"][:, :, F["size_img"]].sum(1) > 0).all()
    assert np.isfinite(out["similarity"]).all() and out["similarity"].shape == (2, 2)


def test_two_pass_records_the_second_pass_with_the_teacher_final_gain():
    model = own_teacher()[1]
    _, capture, *_ = measure(model, "two_pass")
    teacher = model.model.self_distill_teacher.final_norm.detach().float()
    assert torch.equal(capture.final_gain, teacher)
    assert not torch.equal(capture.final_gain, model.model.norm.weight.detach().float())


def test_separate_softmax_writes_its_image_message_through_the_reader_o():
    model = separate()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.conditional_image_o_proj.weight.zero_()
    out, *_ = measure(model, "single")
    # With the reader O at zero no image or sink message reaches text, and the joint
    # softmax this model never runs still reports what image keys would get in it.
    assert np.abs(out["records"][:, :, [F["dla_img"], F["dla_sink"], F["size_img"]]]).max() == 0
    assert out["records"][:, :, F["mass_img"]].max() > 0


def test_ratio_statistics_are_ratios_of_image_sums_on_shared_draws():
    offsets = np.array([0, 2, 5])
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    select = np.array([True, False, True, True, True])
    assert per_image(values, offsets, select).tolist() == [1.0, 12.0]
    weights = bootstrap_weights(2, 200, 0)
    assert weights.shape == (200, 2) and (weights.sum(1) == 2).all()
    numerator, denominator = np.array([1.0, 12.0]), np.array([1.0, 3.0])
    point, low, high = ratio_interval(numerator, denominator, weights)
    assert point == pytest.approx(13.0 / 4.0) and low <= point <= high
    same = difference_interval((numerator, denominator), (numerator, denominator), weights)
    assert same == [0.0, 0.0, 0.0]


def test_two_pass_split_conditions_are_decomposed_as_the_attention_runs_them():
    """Under C1's splits the capture reads the cut mask and inserted rows the second pass
    actually runs: parts still reconstruct every layer, no image message (only the kept
    sink) reaches text below the boundary, and "full" records the committed path exactly."""
    boundary = 2
    _, model = own_teacher()

    def scored():
        torch.manual_seed(0)  # inputs() draws the image
        return measure(model, "two_pass")[0]

    committed = scored()["records"]
    for name in ("full", "a", "b0"):
        probe = SecondPassSplit(model, name, boundary=boundary).install()
        try:
            out = scored()
        finally:
            probe.remove()
        assert out["reconstruction_error"].max() < 1e-4
        assert out["norm_error"] < 1e-5 and out["identity_error"] < 1e-4
        records = out["records"]
        if name == "full":
            np.testing.assert_array_equal(records, committed)
            continue
        below, above = records[:, :boundary], records[:, boundary:]
        for field in ("dla_img", "dla_img_lp", "size_img", "mass_img"):
            assert np.abs(below[:, :, F[field]]).max() == 0
            assert np.abs(above[:, :, F[field]]).max() > 0
        assert below[:, :, F["mass_sink"]].min() > 0
        assert not np.array_equal(records, committed)
