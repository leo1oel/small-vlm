"""Build the evaluation sets of the campaign suite from public, pinned sources.

Run on a login or transfer node with outbound HTTPS (one connection at a time); no GPU,
little memory. Each command is idempotent: it skips work whose outputs already verify.

  hf-cache     download the lmms-eval datasets of tier B (POPE, MMVP, MMStar, VMCBench,
               CV-Bench) at their pinned revisions into $VLM_HF_HOME and build their
               `datasets` cache, so the benchmark jobs read them offline
               (3.5 GB); run it as a CPU job where compute nodes reach Hugging Face
  pope         POPE's 9,000 questions as object statements for the likelihood suite,
               from the pinned lmms-lab/POPE snapshot: $VLM_BENCHMARKS/pope-statements
               (manifest.json and the 500 COCO val2014 images, about 110 MB)
  sugarcrepe   SugarCrepe's 7,511 positive / hard-negative caption pairs at a pinned
               commit, with their COCO val2017 images: $VLM_BENCHMARKS/sugarcrepe
               (downloads the 778 MB val2017 zip once and keeps only the images used)
  all          the three above; several commands may be given

  REPO=$PWD bash -c 'source devtools/cluster_env.sh && uv run --no-sync python \
      devtools/materialize_eval_sets.py all'
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

# Tier-B datasets at the revisions the lmms-eval runs read (docs/evaluation-harnesses.md).
HF_DATASETS = {
    "lmms-lab/POPE": ("4db1276663dfa5eb8ad16a52d24c31a09e470896", ["data/*.parquet", "*.md"]),
    "lmms-lab-eval/MMVP": ("09a45a5d2dcbf69a1e4c16100462bdbc16c48327", None),
    "Lin-Chen/MMStar": ("bc98d668301da7b14f648724866e57302778ab27", None),
    # The TSV copies (1.8 GB) are not read by lmms-eval.
    "suyc21/VMCBench": ("ac748b6f2a4454900477721f2bc9077f55c7c21f", ["data/*.parquet", "*.md"]),
    "nyu-visionx/CV-Bench": ("bc284db50d036958861cb60cdd7b77612052ce0d", None),
}
SUGARCREPE_COMMIT = "0047054b243992f0fad63d6f64f7544862daf846"
SUGARCREPE_SUBSETS = {
    "add_att": 692,
    "add_obj": 2062,
    "replace_att": 788,
    "replace_obj": 1652,
    "replace_rel": 1406,
    "swap_att": 666,
    "swap_obj": 245,
}
COCO_VAL2017_ZIP = "http://images.cocodataset.org/zips/val2017.zip"
POPE_QUESTION = re.compile(r"^Is there an? (?P<object>.+?) in the \w+\s*\?$", re.IGNORECASE)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def download(url: str, destination: Path) -> Path:
    """One sequential download to `destination` (kept when it already exists)."""
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    print(f"downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as sink:
        shutil.copyfileobj(response, sink, length=1 << 22)
    partial.replace(destination)
    return destination


def hf_home() -> Path:
    return Path(
        os.environ.get("VLM_HF_HOME") or os.environ.get("HF_HOME") or "~/.cache/huggingface"
    ).expanduser()


def snapshot(repo: str) -> Path:
    """The pinned snapshot in the hub cache, with refs/main pointing at it: the offline
    benchmark jobs resolve `main`, so the cached ref is what pins their revision."""
    from huggingface_hub import snapshot_download

    revision, patterns = HF_DATASETS[repo]
    path = Path(
        snapshot_download(
            repo_id=repo,
            repo_type="dataset",
            revision=revision,
            allow_patterns=patterns,
            cache_dir=str(hf_home() / "hub"),
            max_workers=1,
        )
    )
    ref = path.parent.parent / "refs" / "main"
    if not ref.is_file() or ref.read_text().strip() != revision:
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(revision)
    return path


# The dataset configurations the lmms-eval tasks load (their YAMLs' dataset_name).
HF_CONFIGS = {"nyu-visionx/CV-Bench": ["2D", "3D"]}


def cmd_hf_cache(_: argparse.Namespace) -> None:
    """Snapshot each dataset, then load it once online: `datasets` offline mode reads
    its processed cache under $VLM_HF_HOME/datasets, not the hub snapshot alone."""
    import datasets

    for repo, (revision, _) in HF_DATASETS.items():
        path = snapshot(repo)
        for name in HF_CONFIGS.get(repo, [None]):
            loaded = datasets.load_dataset(
                repo, name, revision=revision, cache_dir=str(hf_home() / "datasets")
            )
            sizes = {split: len(rows) for split, rows in loaded.items()}
            print(f"{repo} {name or ''}: {path} {sizes}", flush=True)


def cmd_pope(args: argparse.Namespace) -> None:
    import pandas as pd

    out = args.benchmarks / "pope-statements"
    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        print(f"exists: {manifest_path}")
        return
    root = snapshot("lmms-lab/POPE")
    files = sorted(root.glob("data/test-*.parquet"))
    if len(files) != 3:
        raise FileNotFoundError(f"expected three POPE parquet files under {root}/data")
    staging = out.with_name(out.name + ".partial")
    (staging / "images").mkdir(parents=True, exist_ok=True)
    samples = []
    images: dict[str, str] = {}
    for file in files:
        frame = pd.read_parquet(file)
        for row in frame.itertuples(index=False):
            match = POPE_QUESTION.match(str(row.question).strip())
            if match is None:
                raise ValueError(f"unexpected POPE question: {row.question!r}")
            image_key = str(row.image_source)
            if image_key not in images:
                data = row.image["bytes"]
                name = f"images/{image_key}.jpg"
                (staging / name).write_bytes(data)
                images[image_key] = sha256_bytes(data)
            answer = str(row.answer).strip().lower()
            if answer not in ("yes", "no"):
                raise ValueError(f"unexpected POPE answer {row.answer!r}")
            samples.append(
                {
                    "key": f"{row.category}-{row.question_id}",
                    "image_key": image_key,
                    "image": f"images/{image_key}.jpg",
                    "split": str(row.category),
                    "object": match.group("object").strip(),
                    "label": int(answer == "yes"),
                    "question": str(row.question),
                }
            )
    splits = {s["split"] for s in samples}
    if len(samples) != 9000 or len(images) != 500 or splits != {"adversarial", "popular", "random"}:
        raise ValueError(f"POPE has {len(samples)} items, {len(images)} images, splits {splits}")
    if len({s["key"] for s in samples}) != len(samples):
        raise ValueError("POPE item keys are not unique")
    write_json(
        staging / "manifest.json",
        {
            "dataset": "lmms-lab/POPE",
            "revision": HF_DATASETS["lmms-lab/POPE"][0],
            "parquet_sha256": {f.name: sha256_file(f) for f in files},
            "image_sha256": images,
            "n_items": len(samples),
            "samples": samples,
        },
    )
    staging.replace(out)
    print(f"wrote {out}: {len(samples)} statements over {len(images)} images")


def cmd_sugarcrepe(args: argparse.Namespace) -> None:
    out = args.benchmarks / "sugarcrepe"
    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        print(f"exists: {manifest_path}")
        return
    cache = Path(os.environ.get("VLM_SCRATCH", ".")) / "downloads"
    raw = {}
    for subset in SUGARCREPE_SUBSETS:
        url = f"https://raw.githubusercontent.com/RAIVNLab/sugar-crepe/{SUGARCREPE_COMMIT}/data/{subset}.json"
        path = download(url, cache / "sugarcrepe" / SUGARCREPE_COMMIT / f"{subset}.json")
        raw[subset] = path
    samples = []
    for subset, path in raw.items():
        entries = json.loads(path.read_text())
        if len(entries) != SUGARCREPE_SUBSETS[subset]:
            raise ValueError(
                f"{subset} has {len(entries)} pairs, expected {SUGARCREPE_SUBSETS[subset]}"
            )
        for index, entry in sorted(entries.items(), key=lambda kv: int(kv[0])):
            samples.append(
                {
                    "key": f"{subset}-{index}",
                    "subset": subset,
                    "image": f"images/{entry['filename']}",
                    "positive": entry["caption"].strip(),
                    "negative": entry["negative_caption"].strip(),
                }
            )
    wanted = sorted({Path(s["image"]).name for s in samples})
    zip_path = download(COCO_VAL2017_ZIP, cache / "coco" / "val2017.zip")
    staging = out.with_name(out.name + ".partial")
    (staging / "images").mkdir(parents=True, exist_ok=True)
    hashes = {}
    with zipfile.ZipFile(zip_path) as archive:
        for name in wanted:
            data = archive.read(f"val2017/{name}")
            (staging / "images" / name).write_bytes(data)
            hashes[name] = sha256_bytes(data)
    write_json(
        staging / "manifest.json",
        {
            "dataset": "SugarCrepe (RAIVNLab/sugar-crepe)",
            "commit": SUGARCREPE_COMMIT,
            "subset_sha256": {subset: sha256_file(path) for subset, path in raw.items()},
            "images_from": COCO_VAL2017_ZIP,
            "images_zip_sha256": sha256_file(zip_path),
            "image_sha256": hashes,
            "n_items": len(samples),
            "samples": samples,
        },
    )
    staging.replace(out)
    print(f"wrote {out}: {len(samples)} pairs over {len(wanted)} images")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("commands", nargs="+", choices=("hf-cache", "pope", "sugarcrepe", "all"))
    parser.add_argument(
        "--benchmarks", type=Path, default=Path(os.environ.get("VLM_BENCHMARKS", "benchmarks"))
    )
    args = parser.parse_args()
    commands = set(args.commands)
    if commands & {"hf-cache", "all"}:
        cmd_hf_cache(args)
    if commands & {"pope", "all"}:
        cmd_pope(args)
    if commands & {"sugarcrepe", "all"}:
        cmd_sugarcrepe(args)


if __name__ == "__main__":
    main()
