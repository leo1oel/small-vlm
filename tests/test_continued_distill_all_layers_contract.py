"""All-depth continued distillation needs a deep-supervised Stage-1 readout.

The caption-stage retention reads every decoder layer through the shared final
readout (model.norm + Stage-1 distill_projection). A final-only Stage-1
checkpoint never trained intermediate layers for that readout, so load_model
must refuse ``continue_distillation_all_layers`` for it.
"""

import pytest
from hydra import compose, initialize_config_dir

import vlm.models.vision_distill_student as vds
from vlm.vlm import CONFIG_PATH, load_model

CONFIG = "exp-native-qwen3-siglip2-naflex-arm-e-conditional-image-reader-all-depth-retention-caption-full"


def _compose():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        return compose(config_name=CONFIG)


@pytest.mark.parametrize("deep_supervised", [False, True])
def test_all_layer_retention_requires_deep_supervised_stage1(monkeypatch, deep_supervised):
    cfg = _compose()
    assert cfg.model.vision_distill_transplant.continue_distillation_all_layers

    def contract(_checkpoint):
        return {"shared_readout_deep_supervision": deep_supervised}

    sentinel = RuntimeError("validation passed")

    def stop(*_args, **_kwargs):
        raise sentinel

    monkeypatch.setattr(vds, "load_continued_distill_contract", contract)
    # Past the contract checks load_model reads the real checkpoint; stop there.
    monkeypatch.setattr("vlm.vlm.VLMProcessor.from_pretrained", stop, raising=False)
    monkeypatch.setattr("vlm.vlm.AutoConfig.from_pretrained", stop, raising=False)
    with pytest.raises(Exception) as excinfo:
        load_model(cfg.model, cfg.trainer)
    if deep_supervised:
        assert "requires a Stage-1 checkpoint trained with shared_readout" not in str(excinfo.value)
    else:
        assert isinstance(excinfo.value, ValueError)
        assert "continue_distillation_all_layers requires a Stage-1 checkpoint" in str(
            excinfo.value
        )
