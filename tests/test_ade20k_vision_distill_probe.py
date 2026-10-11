import importlib.util
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_SPEC = importlib.util.spec_from_file_location(
    "ade_probe", Path(__file__).parents[1] / "devtools" / "ade20k_vision_distill_probe.py"
)
assert _SPEC and _SPEC.loader
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


def test_patch_and_token_spatial_order():
    image = torch.arange(3 * 224 * 224).reshape(1, 3, 224, 224)
    patches = probe.pixels_to_patches(image)
    assert patches.shape == (1, 196, 768)
    assert torch.equal(patches[0, 14], image[:, :, 16:32, :16].permute(0, 2, 3, 1).reshape(-1))
    tokens = torch.arange(196).reshape(1, 196, 1)
    spatial = probe.tokens_to_map(tokens)
    assert spatial.shape == (1, 1, 14, 14)
    assert spatial[0, 0, 1, 0] == 14


def test_dynamic_tokens_to_map_excludes_right_padding():
    tokens = torch.arange(2 * 8).reshape(2, 8, 1)
    shapes = torch.tensor([[2, 3], [2, 3]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]] * 2, dtype=torch.bool)
    spatial = probe.tokens_to_map(tokens, shapes, mask)
    assert spatial.shape == (2, 1, 2, 3)
    assert spatial[0, 0].tolist() == [[0, 1, 2], [3, 4, 5]]


def test_clip_teacher_features_normalizes_and_removes_cls():
    class Vision(torch.nn.Module):
        pixel_values: torch.Tensor | None = None

        def forward(self, pixel_values, return_dict):
            assert return_dict
            self.pixel_values = pixel_values
            tokens = torch.arange(2 * 197 * 3).reshape(2, 197, 3)
            return type("Output", (), {"last_hidden_state": tokens})

    model = type("Teacher", (), {"vision_model": Vision()})()
    images = torch.zeros(2, 3, 224, 224)
    features = probe.clip_teacher_features(model, images)
    expected = -torch.tensor(probe.CLIP_MEAN) / torch.tensor(probe.CLIP_STD)
    assert torch.allclose(model.vision_model.pixel_values[0, :, 0, 0], expected)
    assert features.shape == (2, 196, 3)
    assert torch.equal(features[0, 0], torch.tensor([3, 4, 5]))


def test_ade_label_conversion_including_ignore():
    converted = probe.convert_ade_labels(torch.tensor([[0, 1, 2, 150]], dtype=torch.uint8))
    assert converted.tolist() == [[255, 0, 1, 149]]


def test_synchronized_geometry_and_fixed_shapes():
    values = np.zeros((100, 200, 3), dtype=np.uint8)
    values[:, 100:] = 255
    image = Image.fromarray(values)
    mask = Image.fromarray((values[..., 0] > 0).astype(np.uint8))
    rgb, labels = probe.train_geometry(image, mask, random.Random(9))
    assert rgb.shape == (3, 224, 224) and labels.shape == (224, 224)
    # Every semantic foreground pixel remains over a bright image pixel.
    assert torch.all(rgb[:, labels == 0].mean(0) > 0.45)
    rgb, labels = probe.validation_geometry(image, mask)
    assert rgb.shape == (3, 224, 224) and labels.shape == (224, 224)
    assert torch.all(labels[:50] == 255) and torch.all(labels[-50:] == 255)


def test_confusion_metrics_hand_computable():
    # class 0: intersection 1, union 2; class 1: intersection 1, union 2.
    target = torch.tensor([[0, 0], [1, 255]])
    prediction = torch.tensor([[0, 1], [1, 0]])
    metrics = probe.segmentation_metrics(probe.confusion_matrix(prediction, target, classes=2))
    assert metrics == {"miou": 0.5, "pixel_accuracy": 2 / 3, "classes_present": 2}


def test_frozen_backbone_trainable_head_contract():
    backbone = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 4))
    probe.freeze_backbone(backbone)
    head = probe.LinearSegmentationHead(4, classes=2)
    assert not backbone.training
    assert not any(parameter.requires_grad for parameter in backbone.parameters())
    assert all(parameter.requires_grad for parameter in head.parameters())
    assert isinstance(head.norm, torch.nn.SyncBatchNorm)
