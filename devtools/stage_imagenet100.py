"""List the ImageNet-100 subset the centroid probe and the zero-shot task read, for Azure.

`geometry_eval.py --tasks centroid` and `likelihood_suite.py --tasks imagenet100_zeroshot`
read only part of ImageNet-1k: the class list, the validation labels, and per class of
ImageNet-100 (every tenth synset) the first 50 training and the 50 validation images.
This script selects exactly those files with the probes' own selection functions
(`likelihood_suite.imagenet100_classes/train/val`) and writes to --output-dir

  imagenet100_manifest.json  the classes and both selections
  files.json                 {path in the ImageNet layout: local path} of every file,
                             the manifest included

so that `upload_azure_checkpoints.py --artifact-files <output-dir>/files.json
imagenet100-50x50` uploads them in the ImageNet layout, with a sha256sums.json, and
`fetch_azure_assets.py --only imagenet100` restores a root those tasks read like the full
dataset:

  LOC_synset_mapping.txt, LOC_val_solution.csv       read whole by the selection
  ILSVRC/Data/CLS-LOC/train/<wnid>/<first 50 by name> 5,000 images
  ILSVRC/Data/CLS-LOC/val/<the class's 50 images>     5,000 images

More than 50 training images per class needs the full dataset (imagenet100_train refuses).

  uv run --no-sync python devtools/stage_imagenet100.py --output-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

PER_CLASS = 50
MANIFEST = "imagenet100_manifest.json"
READ_WHOLE = ("LOC_synset_mapping.txt", "LOC_val_solution.csv")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--imagenet", type=Path, default=Path(os.environ.get("VLM_IMAGENET", ".")))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    from likelihood_suite import imagenet100_classes, imagenet100_train, imagenet100_val

    source = args.imagenet.absolute()
    classes = imagenet100_classes(source)
    train = imagenet100_train(source, classes, PER_CLASS)
    val = imagenet100_val(source, classes, PER_CLASS)
    if len(train) != len(val) or len(train) != PER_CLASS * len(classes):
        raise ValueError(f"expected {PER_CLASS} images per class, got {len(train)} and {len(val)}")
    files = {name: str(source / name) for name in READ_WHOLE}
    files.update((s["image"], str(source / s["image"])) for s in train + val)
    missing = [path for path in files.values() if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} selected files are missing, first {missing[0]}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / MANIFEST
    manifest.write_text(
        json.dumps(
            {
                "source": "ImageNet-1k, Kaggle ILSVRC layout",
                "selection": "devtools/likelihood_suite.py imagenet100_classes/train/val",
                "train_per_class": PER_CLASS,
                "val_per_class": PER_CLASS,
                "classes": classes,
                "train": train,
                "val": val,
            },
            indent=1,
        )
        + "\n"
    )
    files[MANIFEST] = str(manifest.absolute())
    (args.output_dir / "files.json").write_text(json.dumps(files, indent=1) + "\n")
    print(f"{len(files)} files listed in {args.output_dir / 'files.json'}", flush=True)


if __name__ == "__main__":
    main()
