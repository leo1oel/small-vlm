"""Build the fixed COCO Karpathy-test caption-manifest used by the CIDEr and
CLIPScore gate rungs (rungs_generate_captions.py).

Reads the standard Karpathy test split (5000 images, 5 refs each) and resolves
each entry's numeric COCO id to an actual on-cluster jpg under
/gscratch/krishna/datasets/coco/{train2017,val2017} (the Karpathy split was
built against the 2014 file layout; this cluster's cached COCO copy is
2017-organized, but the 2014/2017 releases share the same underlying images
indexed by COCO id, so id-based lookup recovers the exact same picture set).

Writes a fixed-seed subsample manifest: for each image, its resolved jpg path,
COCO id, and its 5 reference captions.
"""

import argparse
import json
import random
import re
from pathlib import Path

KARPATHY_TEST = "/gscratch/krishna/datasets/hake/vcoco/coco_karpathy_test.json"
COCO_ROOT = Path("/gscratch/krishna/datasets/coco")


def coco_id_from_karpathy_name(name: str) -> int:
    # e.g. "val2014/COCO_val2014_000000391895.jpg" -> 391895
    m = re.search(r"(\d+)\.jpg$", name)
    if not m:
        raise ValueError(f"unrecognized karpathy filename: {name}")
    return int(m.group(1))


def resolve_jpg(coco_id: int) -> str | None:
    fname = f"{coco_id:012d}.jpg"
    for split in ("val2017", "train2017"):
        p = COCO_ROOT / split / fname
        if p.exists():
            return str(p)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="subsample size (gate cadence)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    entries = json.load(open(KARPATHY_TEST))
    print(f"karpathy test split: {len(entries)} images (full protocol size)")

    resolved = []
    missing = 0
    for e in entries:
        coco_id = coco_id_from_karpathy_name(e["image"])
        jpg = resolve_jpg(coco_id)
        if jpg is None:
            missing += 1
            continue
        resolved.append({"coco_id": coco_id, "path": jpg, "refs": e["caption"]})

    print(
        f"resolved {len(resolved)}/{len(entries)} karpathy-test images on this cluster's "
        f"COCO cache ({missing} missing)"
    )

    rng = random.Random(args.seed)
    rng.shuffle(resolved)
    subsample = resolved[: args.n] if args.n > 0 else resolved

    out = {
        "source": "coco_karpathy_test (Karpathy split, standard test partition)",
        "karpathy_json": KARPATHY_TEST,
        "coco_root": str(COCO_ROOT),
        "full_resolved_n": len(resolved),
        "full_karpathy_n": len(entries),
        "subsample_n": len(subsample),
        "subsample_seed": args.seed,
        "images": subsample,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"))
    print(f"wrote {args.out}: subsample_n={len(subsample)} (full_resolved_n={len(resolved)})")


if __name__ == "__main__":
    main()
