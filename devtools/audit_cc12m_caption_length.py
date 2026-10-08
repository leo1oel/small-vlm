"""Inspect raw stopping tokens and actual CC12M training preprocessing, read-only."""

import json
import statistics
import tarfile
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from PIL import Image

from vlm.config import register_configs
from vlm.data import get_data_args
from vlm.data.energon_wds import WDSChatTaskEncoder, cook_mm_chat_wds
from vlm.inference.eval import generate_response, load_model
from vlm.utils import conversation as conversation_lib

ROOT = Path("/gpfs/scrubbed/jiawei/vision-distill-stage1/cc12m-ce-20260916")
REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "artifacts/cc12m-caption-length-audit.json"


def main():
    model, processor, _ = load_model(str(ROOT / "dense/full/checkpoint-21423"), bf16=True)
    captions = json.loads((ROOT / "dense/capeval/captions.json").read_text())
    words = [len(c.split()) for c in captions.values()]
    result = {
        "output_words": {"median": statistics.median(words), "mean": statistics.mean(words)},
        "generated": [],
        "training": [],
    }
    original_generate = model.generate
    captured = {}

    def trace(inputs, **kwargs):
        ids = original_generate(inputs, **kwargs)
        captured.update(
            prompt_ids=inputs.cpu().tolist(),
            raw_ids=ids.cpu().tolist(),
            eos_token_id=kwargs.get("eos_token_id"),
            stop_strings=kwargs.get("stop_strings"),
            max_new_tokens=kwargs.get("max_new_tokens"),
            image_patch_counts=[len(x) for x in kwargs["images"]],
        )
        return ids

    model.generate = trace
    ordered = sorted(captions, key=lambda k: (len(captions[k].split()), k))
    selected = list(dict.fromkeys([ordered[i] for i in [0, 30, 75, 149, 150, 200, 250, 285, 299]]))
    for name in selected:
        image = Image.open(
            Path("/gpfs/scrubbed/jiawei/benchmarks/CAPEval/data/image") / name
        ).convert("RGB")
        caption = generate_response(
            model,
            processor,
            "",
            images=image,
            conv_mode="plain",
            temperature=0,
            do_sample=False,
            max_new_tokens=1024,
        )
        ids = captured["raw_ids"][0]
        result["generated"].append(
            dict(
                image=name,
                caption=caption,
                matches_saved=caption == captions[name],
                words=len(caption.split()),
                tokens=len(ids),
                stopped_on_eos=ids[-1] == processor.tokenizer.eos_token_id,
                **captured,
            )
        )
        OUTPUT.write_text(json.dumps(result, indent=2))

    register_configs()
    with initialize_config_dir(config_dir=str(REPO / "src/vlm/config"), version_base=None):
        cfg = compose(config_name="exp-native-cc12m-ce-full")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    encoder = WDSChatTaskEncoder(processor, get_data_args(cfg.dataset, cfg.model))
    # Stratified shard-prefix diagnostic, not a random population estimate.
    for shard in [0, 300, 600, 900, 1200, 1500, 1800, 2175]:
        path = Path("/gpfs/scrubbed/jiawei/datasets/cc12m-wds") / f"cc12m-train-{shard:04d}.tar"
        records = []
        current = {}
        with tarfile.open(path) as tar:
            for member in tar:
                key, suffix = member.name.rsplit(".", 1)
                if current and key != current["__key__"]:
                    records.append(current)
                    if len(records) == 64:
                        break
                    current = {}
                current.update(__key__=key, __restore_key__=(), __subflavors__={})
                current[suffix] = tar.extractfile(member).read()
        for index, sample in enumerate(records):
            caption = sample["txt"].decode("utf-8").strip()
            row = dict(
                shard=shard,
                key=sample["__key__"],
                words=len(caption.split()),
                tokens=len(processor.tokenizer.encode(caption, add_special_tokens=False)),
            )
            if index < 8:
                encoded = encoder.encode_sample(cook_mm_chat_wds(sample))
                batch = encoder.batch([encoded])
                eos = processor.tokenizer.eos_token_id
                labels = batch["labels"][0]
                # Capture the actual spliced labels through the production method.
                seen = {}
                original = model.prepare_inputs_labels_for_multimodal

                def splice(*args, **kwargs):
                    out = original(*args, **kwargs)
                    seen["labels"] = out[5].detach().cpu()
                    return out

                model.prepare_inputs_labels_for_multimodal = splice

                def cuda(value):
                    if isinstance(value, torch.Tensor):
                        return value.to(model.device)
                    if isinstance(value, list):
                        return [cuda(x) for x in value]
                    return value

                with torch.inference_mode():
                    out = model(**{k: cuda(v) for k, v in batch.items()}, use_cache=False)
                model.prepare_inputs_labels_for_multimodal = original
                post = seen["labels"]
                row.update(
                    pre_eos=int((labels == eos).sum()),
                    post_eos=int((post == eos).sum()),
                    post_length=post.shape[-1],
                    supervised_tokens=int((post != -100).sum()),
                    prefix_ids=encoded["input_ids"][:2].tolist(),
                    loss=float(out.loss),
                )
            result["training"].append(row)
    OUTPUT.write_text(json.dumps(result, indent=2))
    print("AUDIT_COMPLETE", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
