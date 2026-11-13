"""Geometry's attention capture (reader_handoff_audit.ReaderCapture) on every SMA-60 reader.

Each reader arm is N-dist plus one way for text to read the image. The capture must run
on every one of them, leave the forward untouched, and close: its base message plus
the reader's delta must equal the real attention output at the caption queries. At the
reader's start (zero writer) an arm reading through N-dist's mixed softmax must give
N-dist's capture, and a source-separated arm, whose text does not see the image there,
must give a zero visual message.
"""

from typing import Any

import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from reader_handoff_audit import ReaderCapture
from test_caption_structure import inputs, tiny_model

from vlm.models.modeling_vlm import init_separate_image_readers, init_source_routed_attention

LAYERS = 2
CONDITIONAL = {"source_routed_attention_mode": "conditional_image_reader"}
SEPARATE = {**CONDITIONAL, "source_conditional_separate_sources": True}
NATIVE = {"source_routed_attention_mode": "none"}
ARMS: dict[str, dict[str, Any]] = {
    "n-reader": CONDITIONAL,
    "n-reader-avr": {**CONDITIONAL, "source_conditional_query_gate": True},
    "n-reader-sep": SEPARATE,
    "n-reader-text-kv": {**SEPARATE, "source_conditional_text_kv_image_read": True},
    # SMA-66's R-JOINT: R-SEP's two paths under the joint softmax.
    "n-reader-joint": {**SEPARATE, "source_conditional_joint_mass": True},
    "n-reader-kv-copy": {**NATIVE, "separate_image_reader": True},
    "n-reader-gains": {
        **NATIVE,
        "separate_image_reader": True,
        "separate_image_reader_reuse_native_projections": True,
    },
}
# Arms whose text reads the image only through the zero-initialized reader at the start.
BLIND = {"n-reader-sep", "n-reader-text-kv"}
# Arms whose visual message is the zero-initialized reader's write alone at the start:
# BLIND, and R-JOINT, whose native O sees only the joint softmax's text part.
SILENT = BLIND | {"n-reader-joint"}
READER = ("conditional_image_", "image_reader_")


def n_dist() -> Any:
    model = tiny_model(**NATIVE).eval()
    # After the Stage-1 transplant the visual Q/K/V/O differ from the text ones, so a
    # text-K/V image read (R-TKV) and a visual one (R-SEP) are distinguishable.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".proj_visual." in name:
                parameter.normal_(std=0.2, generator=torch.Generator().manual_seed(len(name)))
    return model


def arm_model(arm: str, base: Any, *, started: bool) -> Any:
    """The arm on N-dist's weights after the fresh-build reader init (its start), as
    training builds it; ``started`` then moves every reader tensor off its start."""
    model = tiny_model(**ARMS[arm]).eval()
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(any(m in key for m in READER) for key in missing), missing
    init_separate_image_readers(model.model)
    init_source_routed_attention(model.model)
    if started:
        generator = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if any(marker in name for marker in READER):
                    parameter.copy_(0.7 + 0.1 * torch.randn(parameter.shape, generator=generator))
    return model


def capture(model: Any) -> tuple[ReaderCapture, torch.Tensor, torch.Tensor]:
    torch.manual_seed(11)  # inputs() draws the image's patches
    data = inputs()
    media = {"images": data["images"], "image_position_ids": data["image_position_ids"]}
    with torch.no_grad():
        batch = prepare_backbone_batch(
            model, data["input_ids"], data["attention_mask"], data["labels"], media
        )
        plain = run_prepared_backbone(model, batch).last_hidden_state
        bridge = ReaderCapture(
            model, query_mode="caption", capture_layers=set(range(1, LAYERS + 1))
        )
        try:
            captured = run_prepared_backbone(model, batch, bridge).last_hidden_state
        finally:
            bridge.close()
    return bridge, plain, captured


@pytest.mark.parametrize("arm", [None, *ARMS])
def test_capture_runs_closes_and_leaves_the_forward_untouched(arm):
    base = n_dist()
    model = base if arm is None else arm_model(arm, base, started=True)
    bridge, plain, captured = capture(model)
    assert torch.equal(captured, plain)
    assert sorted(bridge.closure) == list(range(LAYERS))
    assert max(bridge.closure.values()) < 1e-5
    assert all(record is not None for record in bridge.layer_records)
    if arm is not None:
        # A started reader writes a visual message into the caption queries.
        assert all(float(bridge.write[i].mean()) > 0 for i in range(LAYERS))
    for index, record in enumerate(bridge.layer_records):
        if arm in BLIND:
            assert record["text_softmax_reads_image"] is False
            assert record["attention_image_mass"] == 0.0
            assert not any(key.startswith("attention_modality_margin") for key in record)
            assert torch.count_nonzero(bridge.image_outputs[index]) == 0
        else:
            assert "text_softmax_reads_image" not in record
            assert 0.0 < record["attention_image_mass"] < 1.0


@pytest.mark.parametrize("arm", ARMS)
def test_capture_at_the_readers_start_is_n_dists_or_a_zero_message(arm):
    base = n_dist()
    reference, native, _ = capture(base)
    bridge, start, _ = capture(arm_model(arm, base, started=False))
    if arm not in SILENT:
        torch.testing.assert_close(start, native, rtol=1e-5, atol=1e-5)
    if arm == "n-reader-joint":
        # The joint softmax is N-dist's: at the first layer, whose input is N-dist's,
        # the image keys hold N-dist's mass.
        assert bridge.layer_records[0]["attention_image_mass"] == pytest.approx(
            reference.layer_records[0]["attention_image_mass"], rel=1e-4, abs=1e-6
        )
    for index in range(LAYERS):
        if arm in SILENT:
            assert torch.count_nonzero(bridge.messages[index]) == 0
            assert torch.count_nonzero(bridge.write[index]) == 0
            continue
        # The conditional reader's widened values round its softmax slightly differently.
        torch.testing.assert_close(
            bridge.messages[index], reference.messages[index], rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(
            bridge.write[index], reference.write[index], rtol=1e-4, atol=1e-5
        )
        for key in ("attention_image_mass", "image_output_over_residual"):
            assert bridge.layer_records[index][key] == pytest.approx(
                reference.layer_records[index][key], rel=1e-4, abs=1e-6
            )


def test_text_kv_image_read_differs_from_the_visual_one():
    base = n_dist()
    sep, _, _ = capture(arm_model("n-reader-sep", base, started=True))
    tkv, _, _ = capture(arm_model("n-reader-text-kv", base, started=True))
    assert not torch.allclose(sep.messages[0], tkv.messages[0])


def test_unsupported_source_separated_variants_are_refused():
    base = n_dist()
    model = arm_model("n-reader-sep", base, started=True)
    model.model.layers[0].self_attn._source_conditional_reuse_text_o = True
    with pytest.raises(ValueError, match="reuse_text_o needs a different capture"):
        ReaderCapture(model, query_mode="caption", capture_layers={1, 2})


def test_geometry_runs_on_a_reloaded_source_separated_checkpoint(
    tmp_path, monkeypatch, require_deepspeed
):
    """geometry_eval end to end on R-TKV, saved and reloaded as tier A loads it."""
    import json
    import sys

    import geometry_eval
    import numpy as np
    from PIL import Image
    from test_inference import _TOKENIZER, BASE_LM, VISION_DIALS, _tiny_vlm_config_kwargs

    from vlm.models.image_processing_raw import RawImageProcessor
    from vlm.models.modeling_vlm import get_dynamic_vlm
    from vlm.models.processing_vlm import VLMProcessor

    VLMForCausalLM, VLMConfig = get_dynamic_vlm(BASE_LM)
    kwargs = _tiny_vlm_config_kwargs()
    kwargs.update(
        conversation_version="plain",
        plain_caption_terminal="eos",
        cross_modal_mask_mode="image_encoder",
        cross_modal_mask_window=[1, 2],
        vision_distill_transplant_num_layers=2,
        visual_expert=True,
        visual_expert_attention=True,
        visual_expert_ffn=False,
        visual_expert_norm=False,
        visual_expert_gate=False,
        visual_expert_layers=None,
        **ARMS["n-reader-text-kv"],
    )
    torch.manual_seed(0)
    model = VLMForCausalLM(VLMConfig(**kwargs)).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "conditional_image_o_proj" in name or ".proj_visual." in name:
                parameter.normal_(std=0.1)
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint)
    VLMProcessor(
        image_processor=RawImageProcessor(**VISION_DIALS), tokenizer=_TOKENIZER
    ).save_pretrained(checkpoint)
    coco = tmp_path / "coco"
    coco.mkdir()
    samples = []
    for index in range(36):
        rng = np.random.default_rng(index)
        Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(
            coco / f"{index}.png"
        )
        words = ("a red ball", "two dogs in snow", "a photo of an apple")[index % 3]
        samples.append({"key": str(index), "image": f"{index}.png", "reference": words})
    (coco / "manifest.json").write_text(json.dumps({"samples": samples}))
    out = tmp_path / "eval"
    argv = ["geometry_eval.py", "--checkpoint", str(checkpoint), "--output-dir", str(out)]
    argv += ["--tasks", "geometry", "--coco1000", str(coco), "--workers", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    geometry_eval.main()
    result = json.loads((out / "geometry.json").read_text())
    layers = [name for name in result["per_layer"] if "attention" in result["per_layer"][name]]
    assert len(layers) == 2 and result["n_pairs"] == 36
    for name in layers:
        attention = result["per_layer"][name]["attention"]
        assert attention["attention_image_mass"] == 0.0
        assert attention["write"] > 0 and attention["reader_closure_max"] < 0.025
        assert "attention_modality_margin" not in attention
    assert np.isfinite(result["per_layer"][result["layers"][-1]]["cka_matched"])
