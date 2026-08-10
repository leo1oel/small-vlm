import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

_SPEC = importlib.util.spec_from_file_location(
    "probe", Path(__file__).parents[1] / "devtools" / "imagenet_vision_distill_probe.py"
)
assert _SPEC and _SPEC.loader
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


def test_imagenet_layout_and_full_data_guard(tmp_path):
    train = tmp_path / "ILSVRC/Data/CLS-LOC/train"
    val = tmp_path / "ILSVRC/Data/CLS-LOC/val"
    for synset in ("n2", "n1"):
        (train / synset).mkdir(parents=True)
        (train / synset / "x.JPEG").touch()
    val.mkdir(parents=True)
    (val / "v.JPEG").touch()
    (tmp_path / "LOC_val_solution.csv").write_text("ImageId,PredictionString\nv,n2 1\n")
    rows, validation, names = probe.imagenet_layout(
        tmp_path, expected_classes=2, expected_train=2, expected_val=1
    )
    assert names == ["n1", "n2"]
    assert [x[1] for x in rows] == [0, 1]
    assert validation[0][1] == 1
    with pytest.raises(ValueError, match="full ImageNet"):
        probe.imagenet_layout(tmp_path, 100, expected_classes=2, expected_train=2, expected_val=1)


def test_pixels_to_patches_preserves_patch_order():
    image = torch.arange(3 * 224 * 224).reshape(1, 3, 224, 224)
    patches = probe.pixels_to_patches(image)
    assert patches.shape == (1, 196, 768)
    assert torch.equal(patches[0, 0], image[:, :, :16, :16].permute(0, 2, 3, 1).reshape(-1))


def test_teacher_representations_returns_exact_raw_patch_tokens_only():
    class Vision:
        def __call__(self, **_):
            return type(
                "Output",
                (),
                {
                    "last_hidden_state": torch.tensor([[[99.0, 99.0], [1.0, 3.0], [5.0, 7.0]]]),
                },
            )()

    class Teacher:
        vision_model = Vision()

    result = probe.teacher_representations(Teacher(), torch.zeros(1, 3, 2, 2))
    assert torch.equal(result, torch.tensor([[[1.0, 3.0], [5.0, 7.0]]]))


def test_aim_attention_probe_architecture_and_fp32_forward():
    head = probe.AttentionPoolingClassifier()
    assert isinstance(head.norm, torch.nn.BatchNorm1d)
    assert head.norm.affine is False and head.norm.eps == 1e-6
    assert head.query.shape == (1, 1, 768)
    assert head.heads == 12
    assert head.k.bias is None and head.v.bias is None and head.classifier.bias is None
    assert not hasattr(head, "q")
    output = head(torch.randn(2, 196, 768, dtype=torch.bfloat16))
    assert output.shape == (2, 1000)
    assert output.dtype == torch.float32


def test_exactly_two_probes_have_identical_initialization_but_independent_bn():
    heads = probe.AttentiveProbeHeads(("teacher_dense", "student_projected"), seed=11)
    assert tuple(heads.probes) == ("teacher_dense", "student_projected")
    assert len(heads.probes) == 2
    teacher = heads.probes["teacher_dense"]
    student = heads.probes["student_projected"]
    for left, right in zip(teacher.parameters(), student.parameters(), strict=True):
        torch.testing.assert_close(left, right)
        assert left is not right
    assert teacher.norm.running_mean is not student.norm.running_mean


def test_transforms_emit_float_224_without_clip_normalization():
    from PIL import Image

    image = Image.fromarray(np.full((300, 400, 3), 255, dtype=np.uint8))
    output = probe.build_transform(False)(image)
    assert output.shape == (3, 224, 224)
    assert output.dtype == torch.float32
    assert torch.allclose(output, torch.ones_like(output))
