import json
import zipfile

import torch

from devtools import e2_language_preservation as e2
from devtools.e2_language_preservation import sequence_nll, text_route_keys


def test_text_route_excludes_private_visual_and_support_tensors() -> None:
    keys = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.proj_visual.weight",
        "model.layers.0.mlp.mlp_visual.up_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.norm.weight",
        "patch_projection.weight",
        "distill_projection.weight",
    ]
    assert text_route_keys(keys) == [
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.norm.weight",
    ]


def test_sequence_nll_scores_next_tokens_only() -> None:
    class Fixed(torch.nn.Module):
        def forward(self, input_ids):
            logits = torch.zeros((*input_ids.shape, 5))
            return type("Output", (), {"logits": logits})

    loss, count = sequence_nll(Fixed(), torch.tensor([[1, 2, 3, 4]]))
    assert count == 3
    assert abs(loss - 3 * torch.log(torch.tensor(5.0)).item()) < 1e-6


def test_load_public_data_reads_pinned_piqa_archive(monkeypatch, tmp_path) -> None:
    archive = tmp_path / "e2_language_preservation/piqa/physicaliqa-train-dev.zip"
    archive.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(
            "physicaliqa-train-dev/dev.jsonl",
            json.dumps({"goal": "goal", "sol1": "one", "sol2": "two"}),
        )
        zf.writestr("physicaliqa-train-dev/dev-labels.lst", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setattr(e2, "PIQA_SHA256", e2.hashlib.sha256(archive.read_bytes()).hexdigest())

    class Tokenizer:
        def __call__(self, text, add_special_tokens=False):
            return type("Tokens", (), {"input_ids": [1, 2]})

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: Tokenizer())

    class Rows(list):
        def select(self, indices):
            return Rows(self[index] for index in indices)

    fake = {
        "Salesforce/wikitext": Rows([{"text": "wiki"}]),
        "Rowan/hellaswag": Rows([{"ctx": "ctx", "endings": ["a", "b"], "label": "0"}]),
        "allenai/ai2_arc": Rows(
            [{"question": "q", "choices": {"label": ["A"], "text": ["a"]}, "answerKey": "A"}]
        ),
    }
    monkeypatch.setattr("datasets.load_dataset", lambda dataset, *a, **k: fake[dataset])
    _, tasks, provenance = e2.load_public_data(2, 1)
    assert tasks["piqa"] == [{"context": "goal", "choices": ["one", "two"], "label": 1}]
    assert e2.PIQA_SHA256 in provenance["piqa"]
