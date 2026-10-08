"""Layerwise ImageNet AIM-style attentive probes for decoder visual tokens.

The frozen checkpoint receives the same augmented 224-pixel ImageNet view at every
depth.  Its own deterministic image preprocessing then constructs the native visual
token stream.  One independent Apple AIMv1-style attention-pooling classifier is
trained after every decoder block.  Every post-block visual state is read through the
checkpoint's one shared final decoder norm before probing.

This is the repository's quick one-epoch attentive intermediate metric, not a
standard published ImageNet benchmark or a reproduction of another model's paper.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from imagenet_vision_distill_probe import AttentionPoolingClassifier, imagenet_layout
from PIL import Image
from torchvision.transforms import InterpolationMode, v2

PROMPT = "What is the main object in this image?"
ADAPTER_ROOT = Path("/gpfs/scrubbed/jiawei/encoder-free-study")


@dataclass(frozen=True)
class ModelSpec:
    tag: str
    family: str
    model_id: str
    revision: str
    status: str
    adapter: str


MODEL_SPECS = {
    row.tag: row
    for row in (
        ModelSpec(
            "neo10_2",
            "NEO",
            "Paranioar/NEO1_0-2B-SFT",
            "3f480ac35419b596938a4d7692044e3f91c108ed",
            "strict-native",
            "neo_v1",
        ),
        ModelSpec(
            "neo10_9",
            "NEO",
            "Paranioar/NEO1_0-9B-SFT",
            "d06e86c9151359d8b69ce71c55b1fc6f8188b3af",
            "strict-native",
            "neo_v2",
        ),
        ModelSpec(
            "neo15_2",
            "NEO",
            "Paranioar/NEO1_5-2B-SFT",
            "105970970eccd7cddf105224a4930342c31733e4",
            "strict-native",
            "neo_v3",
        ),
        ModelSpec(
            "neo15_9",
            "NEO",
            "Paranioar/NEO1_5-9B-SFT",
            "5692d0dbcfada89fa292bc54e85bfde34e41532c",
            "strict-native",
            "neo_v3",
        ),
        ModelSpec(
            "sail",
            "SAIL",
            "ByteDance-Seed/SAIL-7B",
            "45d917ac926daf6f9c3e8633b5025dc226dd2ea8",
            "strict-native",
            "sail",
        ),
        ModelSpec(
            "gemma12",
            "Gemma4",
            "google/gemma-4-12B-it",
            "707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7",
            "strict-native",
            "gemma",
        ),
        ModelSpec(
            "mono",
            "Mono-InternVL",
            "OpenGVLab/Mono-InternVL-2B",
            "2520fdaae7ebe01fc45d6c1621eeaeeca9a2428a",
            "strict-native",
            "mono",
        ),
        ModelSpec(
            "eve2",
            "EVE",
            "BAAI/EVE-7B-HD-v2.0",
            "a6892aeef0778b8ae951ef8fb536d60016d01a25",
            "strict-native",
            "eve2",
        ),
        ModelSpec(
            "fuyu",
            "Fuyu",
            "adept/fuyu-8b",
            "f41defefdb89be0d28cac19d94ce216e37cb6be5",
            "strict-native",
            "fuyu",
        ),
        ModelSpec(
            "eve1",
            "EVE",
            "BAAI/EVE-7B-HD-v1.0",
            "c98db6a330d7e4c754b8e6598358c936de14da81",
            "boundary-case",
            "eve1",
        ),
        ModelSpec(
            "llava15_7",
            "LLaVA",
            "llava-hf/llava-1.5-7b-hf",
            "b234b804b114d9e37bb655e11cbbb5f5e971b7a9",
            "encoder-backed",
            "llava",
        ),
        ModelSpec(
            "qwen25vl_7",
            "Qwen2.5-VL",
            "Qwen/Qwen2.5-VL-7B-Instruct",
            "cc594898137f460bfe9f0759e9844b3ce807cfb5",
            "encoder-backed",
            "qwen25vl",
        ),
    )
}


PINNED_SOURCES = {
    "exp-v1/extract.py": "8287c40bf1c8d04698e591c7c1208b75e119b5654cc1a1a9ca7a796fbadc8900",
    "exp-v2/extract_extended.py": "2040fd317951fca4f87fd02a6e666d22582e20daead33aa9b56357d992eb07e2",
    "exp-v3/extract_phase_a.py": "3d8baa1539a76b15309583cf28dfd9dff5466ab6b7f2ea2122bcc6d644f9840b",
    "exp-v3/extract_phase_b_eve.py": "4a86be14218b553e1005e75c3600d4b6913074e10cec3e7269c4439aced58afe",
    "exp-v3/extract_phase_b_hf.py": "c2830cf42c33216ed339dc768173f54aff9bd3ae70e2ed46fbf854e6a058b72b",
    "exp-v2/vendor/SAIL/modeling_sail.py": (
        "a8f4cf54b5c167fbe867fe2161cccdbcd3d8a48fe982b21eec512a8c2768a2da"
    ),
}


ADAPTER_SOURCE_FILES = {
    "neo_v1": ("exp-v1/extract.py",),
    "neo_v2": ("exp-v1/extract.py", "exp-v2/extract_extended.py"),
    "neo_v3": (
        "exp-v1/extract.py",
        "exp-v2/extract_extended.py",
        "exp-v3/extract_phase_a.py",
    ),
    "mono": ("exp-v1/extract.py",),
    "sail": (
        "exp-v1/extract.py",
        "exp-v2/extract_extended.py",
        "exp-v2/vendor/SAIL/modeling_sail.py",
    ),
    "gemma": ("exp-v1/extract.py", "exp-v2/extract_extended.py"),
    "eve1": (
        "exp-v1/extract.py",
        "exp-v2/extract_extended.py",
        "exp-v3/extract_phase_b_eve.py",
    ),
    "eve2": (
        "exp-v1/extract.py",
        "exp-v2/extract_extended.py",
        "exp-v3/extract_phase_b_eve.py",
    ),
    "fuyu": (
        "exp-v1/extract.py",
        "exp-v2/extract_extended.py",
        "exp-v3/extract_phase_b_hf.py",
    ),
    "llava": (),
    "qwen25vl": (),
}


PIL_TRAIN_TRANSFORM = v2.Compose(
    [
        v2.RandomResizedCrop(224, interpolation=InterpolationMode.BICUBIC),
        v2.RandomHorizontalFlip(0.5),
    ]
)
PIL_VAL_TRANSFORM = v2.Compose(
    [
        v2.Resize(256, interpolation=InterpolationMode.BICUBIC),
        v2.CenterCrop(224),
    ]
)


class PILImageNetDataset:
    """ImageNet rows whose shared augmentation stays as PIL for native processors."""

    def __init__(self, samples, train: bool):
        self.samples = samples
        self.transform = PIL_TRAIN_TRANSFORM if train else PIL_VAL_TRANSFORM

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def pil_collate(batch):
    images, labels = zip(*batch, strict=True)
    return list(images), torch.tensor(labels, dtype=torch.long)


def layer_name(layer: int) -> str:
    return f"layer_{layer:02d}"


def strict_and_boundary_tags() -> tuple[tuple[str, ...], tuple[str, ...]]:
    strict = tuple(tag for tag, spec in MODEL_SPECS.items() if spec.status == "strict-native")
    boundary = tuple(tag for tag, spec in MODEL_SPECS.items() if spec.status == "boundary-case")
    return strict, boundary


def encoder_backed_tags() -> tuple[str, ...]:
    return tuple(tag for tag, spec in MODEL_SPECS.items() if spec.status == "encoder-backed")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_adapter_sources(spec: ModelSpec) -> dict[str, str]:
    records = {}
    for relative in ADAPTER_SOURCE_FILES[spec.adapter]:
        path = ADAPTER_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing pinned adapter source: {path}")
        actual = _sha256(path)
        expected = PINNED_SOURCES[relative]
        if actual != expected:
            raise RuntimeError(
                f"adapter source drift for {path}: expected {expected}, found {actual}"
            )
        records[str(path)] = actual
    return records


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load adapter module {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def _source_module(adapter: str) -> ModuleType:
    if adapter in {"neo_v1", "mono"}:
        path = ADAPTER_ROOT / "exp-v1/extract.py"
    elif adapter in {"neo_v2", "sail", "gemma"}:
        path = ADAPTER_ROOT / "exp-v2/extract_extended.py"
    elif adapter == "neo_v3":
        path = ADAPTER_ROOT / "exp-v3/extract_phase_a.py"
    elif adapter in {"eve1", "eve2"}:
        path = ADAPTER_ROOT / "exp-v3/extract_phase_b_eve.py"
    elif adapter == "fuyu":
        path = ADAPTER_ROOT / "exp-v3/extract_phase_b_hf.py"
    else:
        raise ValueError(adapter)
    return _load_module(path, f"native_attentive_source_{adapter}")


def _token_layout(mask: torch.Tensor) -> tuple[list[int], torch.Tensor]:
    mask = mask.bool()
    counts = mask.sum(1).tolist()
    if any(count == 0 for count in counts):
        raise ValueError(f"every sample needs visual tokens, got {counts}")
    maximum = max(counts)
    valid = torch.arange(maximum, device=mask.device)[None] < torch.tensor(
        counts, device=mask.device
    )[:, None]
    return counts, valid


def masked_tokens(
    state: torch.Tensor,
    mask: torch.Tensor,
    layout: tuple[list[int], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather a batch's selected tokens and pad only when token counts vary."""
    if state.shape[:2] != mask.shape:
        raise ValueError(f"state/mask shape mismatch: {state.shape} vs {mask.shape}")
    mask = mask.bool()
    counts, valid = layout if layout is not None else _token_layout(mask)
    batch, _, dimension = state.shape
    maximum = valid.shape[1]
    if all(count == maximum for count in counts):
        return state[mask].reshape(batch, maximum, dimension), valid
    output = state.new_zeros(batch, maximum, dimension)
    for row, count in enumerate(counts):
        output[row, :count] = state[row, mask[row]]
    return output, valid


def normalized_output_layers(
    hidden_states,
    image_mask: torch.Tensor,
    norm: torch.nn.Module,
    num_layers: int,
    *,
    final_state_normalized: bool,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Select post-block states 1..L and apply one shared final norm at every exit."""
    if hidden_states is None or len(hidden_states) != num_layers + 1:
        raise RuntimeError(
            f"expected {num_layers + 1} hidden states, "
            f"got {None if hidden_states is None else len(hidden_states)}"
        )
    values = []
    common_valid = None
    layout = _token_layout(image_mask)
    for layer in range(1, num_layers + 1):
        tokens, valid = masked_tokens(hidden_states[layer], image_mask, layout)
        if layer != num_layers or not final_state_normalized:
            tokens = norm(tokens)
        if common_valid is None:
            common_valid = valid
        elif not torch.equal(common_valid, valid):
            raise RuntimeError("visual-token padding changed across decoder depth")
        values.append(tokens)
    assert common_valid is not None
    return tuple(values), common_valid


class EVEModelAdapter:
    """Pinned EVE loader with one full checkpoint replica on the local DDP GPU."""

    def __init__(self, spec: ModelSpec, device: torch.device):
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        tag = "eve1" if spec.adapter == "eve1" else "eve2"
        repository = ADAPTER_ROOT / "exp-v3/vendor/EVE"
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip()
        expected_commit = "5af7ca7221049f0e3360fdaab0bd1dbf55d7b959"
        if source_commit != expected_commit:
            raise RuntimeError(
                f"EVE vendor source drift: expected {expected_commit}, found {source_commit}"
            )
        source = repository / ("EVEv1" if tag == "eve1" else "EVEv2")
        sys.path.insert(0, str(source))
        from eve.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from eve.conversation import conv_templates
        from eve.mm_utils import process_images, tokenizer_image_token

        if tag == "eve1":
            from eve.model import EVELlamaForCausalLM as Model
        else:
            from eve.model import EVEQwen2ForCausalLM as Model

        snapshot = snapshot_download(spec.model_id, revision=spec.revision, local_files_only=True)
        config = Model.config_class.from_pretrained(snapshot, local_files_only=True)
        if tag == "eve1":
            processor_path = ADAPTER_ROOT / "exp-v3/vendor/preprocessors/eve-patch14-anypixel-1344"
            template = conv_templates["eve_v1"].copy()
        else:
            processor_path = source / "openai/eve-anyratio-res1600-patch16"
            template = conv_templates["qwen2"].copy()
        config.mm_vision_tower = str(processor_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True, use_fast=tag == "eve2"
        )
        # The original descriptor adapter used device_map="auto" in one-process jobs.
        # A DDP worker must instead own exactly one complete replica on its LOCAL_RANK.
        self.model = Model.from_pretrained(
            snapshot,
            config=config,
            local_files_only=True,
            low_cpu_mem_usage=True,
            dtype=config.dtype,
            attn_implementation="sdpa",
        ).to(device)
        self.model.resize_token_embeddings(len(self.tokenizer))
        self.model.eval()
        self.device = device
        self.tag = tag
        self.process_images = process_images
        self.tokenizer_image_token = tokenizer_image_token
        self.image_processor = self.model.get_vision_tower().image_processor
        template.append_message(template.roles[0], f"{DEFAULT_IMAGE_TOKEN}\n{PROMPT}")
        template.append_message(template.roles[1], None)
        self.prompt = template.get_prompt()
        self.input_ids_one = self.tokenizer_image_token(
            self.prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        )
        if int(self.input_ids_one.eq(IMAGE_TOKEN_INDEX).sum()) != 1:
            raise RuntimeError(f"{tag}: fixed prompt needs exactly one image placeholder")
        self.placeholder_index = int(torch.where(self.input_ids_one == IMAGE_TOKEN_INDEX)[0][0])
        self.num_blocks = int(self.model.config.num_hidden_layers)
        self.norm = self.model.model.norm
        self.stream_metadata = {
            "source": "LM visual-token stream from official pinned EVE implementation",
            "entry": (
                "Conv2d patch embed, one local aggregation attention and one global pooling "
                "attention, then MLP projector"
                if tag == "eve1"
                else "Conv2d patch embed, GELU, and Conv2d downsampling/projection"
            ),
            "decoder": (
                "Llama decoder"
                if tag == "eve1"
                else "Qwen2 decoder with modality-routed visual branches inside every block"
            ),
            "vendor_source_commit": source_commit,
        }

    def _inputs(self, images):
        input_ids = self.input_ids_one.unsqueeze(0).repeat(len(images), 1).to(self.device)
        attention_mask = torch.ones_like(input_ids)
        pixels = self.process_images(images, self.image_processor, None)
        if not isinstance(pixels, torch.Tensor):
            raise RuntimeError(f"{self.tag}: native processor returned ragged images")
        return input_ids, attention_mask, pixels.to(self.device, dtype=self.model.dtype)


class HFEncoderBackedAdapter:
    """Pinned HF VLM whose projected vision features occupy decoder token slots."""

    def __init__(self, spec: ModelSpec, device: torch.device):
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor

        snapshot = snapshot_download(
            spec.model_id,
            revision=spec.revision,
            allow_patterns=[
                "*.json",
                "*.jinja",
                "*.model",
                "*.safetensors",
                "*.txt",
                "*.tiktoken",
                "merges.txt",
                "vocab.json",
            ],
            local_files_only=True,
        )
        self.processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        if spec.adapter == "llava":
            from transformers import LlavaForConditionalGeneration as Model
        elif spec.adapter == "qwen25vl":
            from transformers import Qwen2_5_VLForConditionalGeneration as Model
        else:
            raise ValueError(spec.adapter)
        self.model = Model.from_pretrained(
            snapshot,
            local_files_only=True,
            low_cpu_mem_usage=True,
            dtype="auto",
        ).to(device)
        self.model.eval()
        self.device = device
        self.dtype = next(self.model.parameters()).dtype
        language_model = self.model.model.language_model
        self.num_blocks = len(language_model.layers)
        self.norm = language_model.norm
        image_token_id = getattr(self.model.config, "image_token_index", None)
        if image_token_id is None:
            image_token_id = getattr(self.model.config, "image_token_id", None)
        if image_token_id is None:
            raise RuntimeError(f"{spec.tag}: checkpoint config has no image token id")
        self.image_token_id = int(image_token_id)
        self.prompt = self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
            add_generation_prompt=True,
        )
        self.stream_metadata = {
            "source": "vision-encoder output after the checkpoint projector/merger, inserted into the LLM sequence",
            "entry": (
                "CLIP ViT-L/14-336 patch features through the LLaVA two-layer MLP projector"
                if spec.adapter == "llava"
                else "Qwen2.5-VL vision-transformer features after spatial patch merging"
            ),
            "decoder": (
                "Vicuna/Llama decoder"
                if spec.adapter == "llava"
                else "Qwen2.5 decoder"
            ),
            "vision_encoder_layers_probed": False,
        }

    def prepare(self, images):
        encoded = self.processor(
            images=images,
            text=[self.prompt] * len(images),
            padding=True,
            return_tensors="pt",
        )
        encoded = {
            key: (
                value.to(self.device, dtype=self.dtype)
                if isinstance(value, torch.Tensor) and value.is_floating_point()
                else value.to(self.device)
                if isinstance(value, torch.Tensor)
                else value
            )
            for key, value in encoded.items()
        }
        image_mask = encoded["input_ids"].eq(self.image_token_id)
        counts = image_mask.sum(1)
        if torch.any(counts == 0):
            raise RuntimeError(f"image processor emitted empty decoder visual slots: {counts.tolist()}")
        return encoded, image_mask


class NativeTokenBackbone:
    """Dense post-block visual tokens from one frozen VLM checkpoint."""

    def __init__(self, spec: ModelSpec, device: torch.device):
        verify_adapter_sources(spec)
        self.spec = spec
        self.device = device
        source = None
        if spec.adapter in {"llava", "qwen25vl"}:
            implementation = HFEncoderBackedAdapter(spec, device)
        else:
            source = _source_module(spec.adapter)
        if spec.adapter == "neo_v1":
            implementation = source.NEOExtractor("neo", spec.model_id, spec.revision, device)
        elif spec.adapter == "neo_v2":
            implementation = source.base.NEOExtractor("neo", spec.model_id, spec.revision, device)
        elif spec.adapter == "neo_v3":
            implementation = source.base.NEOExtractor("neo", spec.model_id, spec.revision, device)
        elif spec.adapter == "mono":
            implementation = source.MonoExtractor(spec.model_id, spec.revision, device)
        elif spec.adapter == "sail":
            implementation = source.SailExtractor(spec.model_id, spec.revision, device)
        elif spec.adapter == "gemma":
            implementation = source.GenericHFExtractor(
                "gemma12", spec.model_id, spec.revision, device
            )
        elif spec.adapter in {"eve1", "eve2"}:
            implementation = EVEModelAdapter(spec, device)
        elif spec.adapter == "fuyu":
            implementation = source.FuyuExtractor(spec.model_id, spec.revision, device)
        elif spec.adapter not in {"llava", "qwen25vl"}:
            raise ValueError(spec.adapter)
        self.impl = implementation
        self.base_module = (
            source if spec.adapter in {"neo_v1", "mono"} else getattr(source, "base", None)
        )
        self.model = implementation.model
        self.num_layers = int(implementation.num_blocks)
        self.norm = implementation.norm if hasattr(implementation, "norm") else None
        if self.norm is None and (spec.adapter.startswith("neo") or spec.adapter == "mono"):
            self.norm = self.model.language_model.model.norm
        if self.norm is None:
            raise RuntimeError(f"{spec.tag}: adapter did not expose the shared final norm")
        norm_weight = getattr(self.norm, "weight", None)
        if norm_weight is None:
            raise RuntimeError(f"{spec.tag}: final norm does not expose its width")
        self.dimension = int(norm_weight.numel())
        self.stream_metadata = implementation.stream_metadata
        self.minimum_tokens = torch.tensor(torch.iinfo(torch.long).max, device=device)
        self.maximum_tokens = torch.tensor(0, device=device)
        self.precision = str(next(self.model.parameters()).dtype).removeprefix("torch.")
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def _record_tokens(self, valid: torch.Tensor) -> None:
        counts = valid.sum(1)
        self.minimum_tokens = torch.minimum(self.minimum_tokens, counts.min())
        self.maximum_tokens = torch.maximum(self.maximum_tokens, counts.max())

    def _finish(self, values, valid):
        if len(values) != self.num_layers:
            raise RuntimeError(
                f"{self.spec.tag}: expected {self.num_layers} layer outputs, got {len(values)}"
            )
        if any(value.shape[-1] != self.dimension for value in values):
            raise RuntimeError(
                f"{self.spec.tag}: unexpected representation widths "
                f"{[tuple(value.shape) for value in values]}"
            )
        self._record_tokens(valid)
        return tuple(values), valid

    @torch.inference_mode()
    def __call__(self, images):
        adapter = self.spec.adapter
        if adapter.startswith("neo"):
            values, valid = self._neo(images)
        elif adapter == "mono":
            values, valid = self._mono(images)
        elif adapter == "sail":
            values, valid = self._sail(images)
        elif adapter == "gemma":
            values, valid = self._gemma(images)
        elif adapter in {"eve1", "eve2"}:
            values, valid = self._eve(images)
        elif adapter == "fuyu":
            values, valid = self._fuyu(images)
        elif adapter in {"llava", "qwen25vl"}:
            values, valid = self._hf_encoder_backed(images)
        else:
            raise ValueError(adapter)
        return self._finish(values, valid)

    def _neo(self, images):
        impl = self.impl
        pixels = self.base_module.image_net_tensor(images, 256)
        batch_size = len(images)
        patches = (
            pixels.reshape(batch_size, 3, 16, 16, 16, 16)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(-1, 768)
            .to(self.device, dtype=torch.bfloat16)
        )
        grid_hw = torch.tensor([[16, 16]] * batch_size, device=self.device)
        encoded = impl.tokenizer([impl.query] * batch_size, padding=True, return_tensors="pt").to(
            self.device
        )
        input_ids = encoded["input_ids"]
        image_mask = input_ids.eq(self.model.img_context_token_id)
        if not torch.all(image_mask.sum(1) == 64):
            raise RuntimeError(f"{self.spec.tag}: image-token counts {image_mask.sum(1).tolist()}")
        visual = self.model.extract_feature(patches, grid_hw=grid_hw).reshape(batch_size, 64, -1)
        state = self.model.language_model.get_input_embeddings()(input_ids).clone()
        state[image_mask] = visual.reshape(-1, visual.shape[-1]).to(state.dtype)
        indexes = self.model.get_thw_indexes(input_ids[0], grid_hw[:1])
        attention_mask = impl._mask(indexes).to(state.dtype)
        values = []
        common_valid = None
        layout = _token_layout(image_mask)
        for decoder_layer in self.model.language_model.model.layers:
            state = decoder_layer(
                state,
                indexes=indexes,
                attention_mask=attention_mask,
                past_key_values=None,
                use_cache=False,
            )
            if isinstance(state, tuple):
                state = state[0]
            tokens, valid = masked_tokens(state, image_mask, layout)
            values.append(self.norm(tokens))
            if common_valid is None:
                common_valid = valid
        assert common_valid is not None
        return tuple(values), common_valid

    def _mono(self, images):
        impl = self.impl
        pixels = self.base_module.image_net_tensor(images, 448).to(
            self.device, dtype=torch.bfloat16
        )
        encoded = impl.tokenizer([impl.query] * len(images), padding=True, return_tensors="pt").to(
            self.device
        )
        input_ids = encoded["input_ids"]
        image_mask = input_ids.eq(self.model.img_context_token_id)
        if not torch.all(image_mask.sum(1) == self.model.num_image_token):
            raise RuntimeError(f"mono: image-token counts {image_mask.sum(1).tolist()}")
        visual = self.model.extract_feature(pixels)
        state = self.model.language_model.get_input_embeddings()(input_ids).clone()
        state[image_mask] = visual.reshape(-1, visual.shape[-1]).to(state.dtype)
        output = self.model.language_model.model(
            inputs_embeds=state,
            attention_mask=encoded["attention_mask"],
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
            visual_token_mask=image_mask[..., None].to(state.dtype),
        )
        return normalized_output_layers(
            output.hidden_states,
            image_mask,
            self.norm,
            self.num_layers,
            final_state_normalized=True,
        )

    def _sail(self, images):
        impl = self.impl
        pixels = self.base_module.image_net_tensor(images, 224)
        batch = len(images)
        patches = (
            pixels.reshape(batch, 3, impl.grid, impl.patch_size, impl.grid, impl.patch_size)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(batch * impl.patch_count, -1)
            .to(self.device, dtype=torch.bfloat16)
        )
        encoded = impl.tokenizer(
            [impl.query] * batch,
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        input_ids = encoded["input_ids"]
        image_mask = input_ids.eq(impl.tokenizer.vis_patch_tok_id)
        if not torch.all(image_mask.sum(1) == impl.patch_count):
            raise RuntimeError(f"sail: patch-token counts {image_mask.sum(1).tolist()}")
        vision_indices = torch.full_like(input_ids, -1)
        for row in range(batch):
            vision_indices[row, image_mask[row]] = (
                torch.arange(impl.patch_count, device=self.device) + row * impl.patch_count
            )
        length = input_ids.shape[1]
        prefix_length = impl.patch_count + 2
        allowed = torch.tril(torch.ones(length, length, dtype=torch.bool, device=self.device))
        allowed[:prefix_length, :prefix_length] = True
        output = self.model.model(
            input_ids=input_ids,
            attention_mask=allowed[None, None].expand(batch, -1, -1, -1),
            vision_patch_indices=vision_indices,
            vision_patches=patches,
            position_ids=impl._position_ids(input_ids),
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        return normalized_output_layers(
            output.hidden_states,
            image_mask,
            self.norm,
            self.num_layers,
            final_state_normalized=True,
        )

    def _gemma(self, images):
        encoded = self.impl._prepare(images)
        image_mask = encoded["input_ids"].eq(self.impl.image_token_id)
        output = self.model.model(
            **encoded,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        return normalized_output_layers(
            output.hidden_states,
            image_mask,
            self.norm,
            self.num_layers,
            final_state_normalized=True,
        )

    def _eve(self, images):
        impl = self.impl
        input_ids, attention_mask, pixels = impl._inputs(images)
        if impl.tag == "eve1":
            prepared_ids, prepared_attention, past, inputs_embeds, _labels, _patch_hw = (
                self.model.prepare_inputs_labels_for_multimodal(
                    input_ids, attention_mask, None, None, pixels
                )
            )
            if prepared_ids is not None or past is not None:
                raise RuntimeError("eve1: multimodal preparation did not return direct embeddings")
            output = self.model.model(
                inputs_embeds=inputs_embeds,
                attention_mask=prepared_attention,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            added = inputs_embeds.shape[1] - (input_ids.shape[1] - 1)
            image_mask = torch.zeros(inputs_embeds.shape[:2], dtype=torch.bool, device=self.device)
            image_mask[:, impl.placeholder_index : impl.placeholder_index + added] = True
        else:
            prepared = self.model.prepare_inputs_labels_for_multimodal(
                input_ids, None, attention_mask, None, None, pixels
            )
            prepared_ids, position_ids, prepared_attention, past, inputs_embeds, _, visual_mask = (
                prepared
            )
            if prepared_ids is not None or past is not None:
                raise RuntimeError("eve2: multimodal preparation did not return direct embeddings")
            image_mask = visual_mask.squeeze(-1).bool()
            output = self.model.model(
                inputs_embeds=inputs_embeds,
                attention_mask=prepared_attention,
                position_ids=position_ids,
                visual_token_mask=visual_mask,
                use_cache=False,
                output_hidden_states=True,
                output_attentions=False,
                return_dict=True,
            )
        return normalized_output_layers(
            output.hidden_states,
            image_mask,
            self.norm,
            self.num_layers,
            final_state_normalized=True,
        )

    def _fuyu(self, images):
        impl = self.impl
        encoded = impl.processor(
            images=images,
            text=[PROMPT] * len(images),
            padding=True,
            return_tensors="pt",
        )
        patches = encoded.pop("image_patches")
        if isinstance(patches, list):
            shapes = {tuple(value.shape[1:]) for value in patches}
            if len(patches) != len(images) or len(shapes) != 1:
                raise RuntimeError(
                    f"fuyu: native processor returned incompatible patch batches: "
                    f"{[tuple(value.shape) for value in patches]}"
                )
            patches = torch.cat(patches, dim=0)
        encoded = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in encoded.items()
        }
        encoded["image_patches"] = patches.to(
            self.device,
            dtype=self.model.model.vision_embed_tokens.weight.dtype
        )
        image_mask = encoded["input_ids"].eq(self.model.config.image_token_id)
        counts = image_mask.sum(1)
        if torch.any(counts != encoded["image_patches"].shape[1]):
            raise RuntimeError(
                "fuyu: image placeholder/patch mismatch: "
                f"{counts.tolist()} vs {encoded['image_patches'].shape[1]}"
            )
        captured = {}
        handles = []
        common_valid = None
        layout = _token_layout(image_mask)
        for block_number, layer in enumerate(self.model.model.language_model.layers, 1):

            def capture(_module, _inputs, output, number=block_number):
                nonlocal common_valid
                state = output[0] if isinstance(output, tuple) else output
                tokens, valid = masked_tokens(state, image_mask, layout)
                captured[number] = self.norm(tokens)
                if common_valid is None:
                    common_valid = valid

            handles.append(layer.register_forward_hook(capture))
        try:
            self.model.model(**encoded, use_cache=False, return_dict=True)
        finally:
            for handle in handles:
                handle.remove()
        missing = sorted(set(range(1, self.num_layers + 1)) - captured.keys())
        if missing:
            raise RuntimeError(f"fuyu: missing hooked states at layers {missing}")
        assert common_valid is not None
        return tuple(captured[layer] for layer in range(1, self.num_layers + 1)), common_valid

    def _hf_encoder_backed(self, images):
        encoded, image_mask = self.impl.prepare(images)
        output = self.model.model(
            **encoded,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        return normalized_output_layers(
            output.hidden_states,
            image_mask,
            self.norm,
            self.num_layers,
            final_state_normalized=True,
        )


class LayerwiseAttentiveHeads(torch.nn.Module):
    """Independent AIM heads with one vectorized, mathematically equivalent layerwise BN."""

    def __init__(self, num_layers: int, dimension: int, classes: int, seed: int):
        super().__init__()
        self.num_layers = num_layers
        self.dimension = dimension
        # Concatenating depth into the feature axis performs the same independent
        # non-affine BN as one BatchNorm1d(H) per layer, but SyncBN needs one collective
        # per microbatch rather than L collectives.
        self.normalizer = torch.nn.BatchNorm1d(num_layers * dimension, eps=1e-6, affine=False)
        self.probes = torch.nn.ModuleDict()
        for layer in range(1, num_layers + 1):
            # Heads are initialized on CPU and moved together after construction;
            # do not snapshot every visible GPU's RNG once per decoder layer.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                head = AttentionPoolingClassifier(
                    dimension=dimension, classes=classes, heads=dimension // 64
                )
            head.norm = torch.nn.Identity()
            self.probes[layer_name(layer)] = head

    def _normalize(self, representations, valid_mask):
        if len(representations) != self.num_layers:
            raise ValueError("representation count does not match probe depth")
        shape = representations[0].shape
        if any(value.shape != shape for value in representations):
            raise ValueError("all decoder layers must use one padded visual-token geometry")
        batch, length, dimension = shape
        if dimension != self.dimension or valid_mask.shape != (batch, length):
            raise ValueError("representation width or valid mask is incompatible with the heads")
        stacked = torch.stack([value.detach().float() for value in representations], dim=2)
        flat = stacked.reshape(batch * length, self.num_layers * dimension)
        selected = valid_mask.reshape(-1)
        normalized = torch.zeros_like(flat)
        normalized[selected] = self.normalizer(flat[selected])
        normalized = normalized.reshape(batch, length, self.num_layers, dimension)
        return normalized.unbind(dim=2)

    def forward(self, representations, valid_mask, labels=None):
        import torch.nn.functional as F

        normalized = self._normalize(representations, valid_mask)
        logits = {
            layer_name(layer): self.probes[layer_name(layer)](normalized[layer - 1], valid_mask)
            for layer in range(1, self.num_layers + 1)
        }
        if labels is None:
            return logits
        return sum(F.cross_entropy(candidate, labels) for candidate in logits.values())


def _distributed():
    import torch.distributed as dist

    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank() if world > 1 else 0
    return rank, world, device


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _layout(cache: Path | None, imagenet_root: Path, rank: int, world: int):
    import torch.distributed as dist

    if cache is None:
        return imagenet_layout(imagenet_root)
    if rank == 0 and not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        rows = imagenet_layout(imagenet_root)
        temporary = cache.with_suffix(cache.suffix + ".tmp")
        torch.save(rows, temporary)
        temporary.replace(cache)
    if world > 1:
        dist.barrier()
    return torch.load(cache, map_location="cpu", weights_only=False)


def _checkpoint_provenance(spec: ModelSpec) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            spec.model_id,
            revision=spec.revision,
            allow_patterns=["*.safetensors", "pytorch_model*.bin"],
            local_files_only=True,
        )
    )
    paths = sorted(snapshot.glob("*.safetensors")) + sorted(snapshot.glob("pytorch_model*.bin"))
    if not paths:
        raise RuntimeError(f"{spec.model_id}@{spec.revision}: no cached checkpoint weights")
    return {
        "snapshot": str(snapshot),
        "weight_files": [
            {
                "name": path.name,
                "size_bytes": path.resolve().stat().st_size,
                "hf_blob": path.resolve().name,
            }
            for path in paths
        ],
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=tuple(MODEL_SPECS))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--layout-cache", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--train-batches", type=int, help="per-rank smoke limit")
    parser.add_argument("--val-batches", type=int, help="per-rank smoke limit")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1000)
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("native attentive probing requires CUDA")
    if args.gradient_accumulation_steps <= 0:
        raise ValueError("gradient accumulation must be positive")
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    rank, world, device = _distributed()
    torch.manual_seed(args.seed + rank)
    spec = MODEL_SPECS[args.tag]
    source_records = verify_adapter_sources(spec)
    train_rows, val_rows, synsets = _layout(args.layout_cache, args.imagenet_root, rank, world)

    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler

    train_dataset = PILImageNetDataset(train_rows, train=True)
    val_dataset = PILImageNetDataset(val_rows, train=False)
    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed
    )
    val_sampler = DistributedSampler(
        val_dataset, num_replicas=world, rank=rank, shuffle=False, drop_last=False
    )
    loader_kwargs = {
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
        "collate_fn": pil_collate,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        sampler=val_sampler,
        drop_last=False,
        **loader_kwargs,
    )
    train_batches = len(train_loader) if args.train_batches is None else args.train_batches
    val_batches = len(val_loader) if args.val_batches is None else args.val_batches
    if not 0 < train_batches <= len(train_loader):
        raise ValueError(f"train-batches must be in [1, {len(train_loader)}]")
    if not 0 < val_batches <= len(val_loader):
        raise ValueError(f"val-batches must be in [1, {len(val_loader)}]")

    load_started = time.monotonic()
    backbone = NativeTokenBackbone(spec, device)
    if rank == 0:
        print(
            f"loaded {spec.model_id}@{spec.revision} on {device} in "
            f"{time.monotonic() - load_started:.1f}s; layers={backbone.num_layers} "
            f"width={backbone.dimension} precision={backbone.precision}",
            flush=True,
        )
    raw_heads = LayerwiseAttentiveHeads(
        backbone.num_layers, backbone.dimension, len(synsets), args.seed
    ).to(device)
    if world > 1:
        raw_heads = torch.nn.SyncBatchNorm.convert_sync_batchnorm(raw_heads)
    heads = (
        DistributedDataParallel(raw_heads, device_ids=[device.index], broadcast_buffers=False)
        if world > 1
        else raw_heads
    )
    optimizer = torch.optim.AdamW(
        raw_heads.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    updates_per_epoch = math.ceil(train_batches / args.gradient_accumulation_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * updates_per_epoch, eta_min=0.0
    )

    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)
        heads.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_started = time.monotonic()
        for batch_index, (images, labels) in enumerate(train_loader):
            if batch_index == train_batches:
                break
            labels = labels.to(device, non_blocking=True)
            representations, valid = backbone(images)
            window_start = (
                batch_index // args.gradient_accumulation_steps
            ) * args.gradient_accumulation_steps
            window_size = min(args.gradient_accumulation_steps, train_batches - window_start)
            window_end = batch_index + 1 == window_start + window_size
            sync = heads.no_sync() if world > 1 and not window_end else contextlib.nullcontext()
            with sync:
                loss = heads(representations, valid, labels) / window_size
                loss.backward()
            if window_end:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if rank == 0 and (
                batch_index == 0
                or (batch_index + 1) % args.log_every == 0
                or batch_index + 1 == train_batches
            ):
                print(
                    f"train epoch={epoch + 1}/{args.epochs} "
                    f"batch={batch_index + 1}/{train_batches} "
                    f"loss={float(loss.detach()) * window_size:.4f} "
                    f"elapsed={time.monotonic() - epoch_started:.1f}s",
                    flush=True,
                )
        if world > 1:
            import torch.distributed as dist

            dist.barrier()

    raw_heads.eval()
    counts = {
        layer_name(layer): torch.zeros(3, dtype=torch.long, device=device)
        for layer in range(1, backbone.num_layers + 1)
    }
    validation_started = time.monotonic()
    with torch.inference_mode():
        for batch_index, (images, labels) in enumerate(val_loader):
            if batch_index == val_batches:
                break
            labels = labels.to(device, non_blocking=True)
            representations, valid = backbone(images)
            logits = raw_heads(representations, valid)
            for name, candidate in logits.items():
                counts[name][0] += (candidate.argmax(1) == labels).sum()
                counts[name][1] += (
                    (candidate.topk(5, dim=1).indices == labels[:, None]).any(1).sum()
                )
                counts[name][2] += labels.numel()
            if rank == 0 and (
                batch_index == 0
                or (batch_index + 1) % args.log_every == 0
                or batch_index + 1 == val_batches
            ):
                print(
                    f"val batch={batch_index + 1}/{val_batches} "
                    f"elapsed={time.monotonic() - validation_started:.1f}s",
                    flush=True,
                )
    if world > 1:
        import torch.distributed as dist

        for count in counts.values():
            dist.all_reduce(count)
        token_range = torch.stack([backbone.minimum_tokens, backbone.maximum_tokens])
        dist.all_reduce(token_range[:1], op=dist.ReduceOp.MIN)
        dist.all_reduce(token_range[1:], op=dist.ReduceOp.MAX)
        minimum_tokens, maximum_tokens = map(int, token_range.tolist())
    else:
        minimum_tokens, maximum_tokens = map(
            int, torch.stack([backbone.minimum_tokens, backbone.maximum_tokens]).tolist()
        )
    memory_gib = torch.tensor(
        [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
        dtype=torch.float64,
        device=device,
    ).div_(1024**3)
    if world > 1:
        dist.all_reduce(memory_gib, op=dist.ReduceOp.MAX)
    expected_validation = len(val_rows) if args.val_batches is None else None
    observed_validation = int(next(iter(counts.values()))[2])
    if expected_validation is not None and observed_validation != expected_validation:
        raise RuntimeError(
            f"validation coverage mismatch: expected {expected_validation}, got {observed_validation}"
        )
    results = {
        name: {
            "layer": layer,
            "top1": float(counts[name][0] / counts[name][2]),
            "top5": float(counts[name][1] / counts[name][2]),
        }
        for layer in range(1, backbone.num_layers + 1)
        for name in (layer_name(layer),)
    }
    if rank == 0:
        import torchvision
        import transformers

        args.output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = _checkpoint_provenance(spec)
        probe_parameters = sum(parameter.numel() for parameter in raw_heads.parameters())
        protocol = {
            "name": "quick_full_imagenet_aim_style_attentive_intermediate_metric",
            "provenance": (
                "not a standard published benchmark; one-epoch intermediate representation "
                "diagnostic using the repository's existing AIM-style head and recipe"
            ),
            "model": asdict(spec),
            "checkpoint": checkpoint,
            "adapter_sources": source_records,
            "stream": backbone.stream_metadata,
            "representations": (
                "post-block visual-token states for every decoder layer 1..L, each read "
                "through the checkpoint's one shared final decoder norm"
            ),
            "prompt": PROMPT,
            "visual_tokens_per_sample_observed": [minimum_tokens, maximum_tokens],
            "architecture": (
                "Apple AIMv1 AttentionPoolingClassifier: non-affine BatchNorm1d(eps=1e-6), "
                "learned query N(0,.02), bias-free K/V, 64-dim attention heads, no output "
                "projection/MLP, bias-free representation-to-1000 classifier"
            ),
            "batch_norm_implementation": (
                "independent per-layer feature statistics concatenated into one mathematically "
                "equivalent BatchNorm1d(L*H); SyncBatchNorm across ranks"
                if world > 1
                else "independent per-layer feature statistics in vectorized BatchNorm1d(L*H)"
            ),
            "paired_initialization": "all layer probes identically seeded with independent parameters",
            "dataset": str(args.imagenet_root.resolve()),
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "observed_validation_samples": observed_validation,
            "classes": len(synsets),
            "epochs": args.epochs,
            "train_batches_per_rank": train_batches,
            "val_batches_per_rank": val_batches,
            "per_rank_batch": args.batch_size,
            "per_rank_val_batch": args.val_batch_size,
            "world_size": world,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "nominal_global_batch": (args.batch_size * world * args.gradient_accumulation_steps),
            "seed": args.seed,
            "optimizer": "AdamW over probe parameters only",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "schedule": "cosine_to_zero",
            "probe_precision": "FP32",
            "probe_parameters": probe_parameters,
            "backbone_precision": f"frozen checkpoint-native {backbone.precision}",
            "peak_cuda_memory_gib": {
                "allocated": float(memory_gib[0]),
                "reserved": float(memory_gib[1]),
            },
            "train_transform": (
                "RandomResizedCrop(224,bicubic), RandomHorizontalFlip(.5), then native processor"
            ),
            "val_transform": (
                "Resize(shorter=256,bicubic), CenterCrop(224), then native processor"
            ),
            "selection": "none; one independently trained probe after every decoder block",
            "software": {
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "transformers": transformers.__version__,
            },
            "slurm": {
                "job_id": os.environ.get("SLURM_JOB_ID"),
                "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
                "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            },
        }
        output = {"protocol": protocol, "layers": results}
        _atomic_json(args.output_dir / "results.json", output)
        print(json.dumps(output, indent=2), flush=True)
    if world > 1:
        import torch.distributed as dist

        dist.destroy_process_group()


if __name__ == "__main__":
    main()
