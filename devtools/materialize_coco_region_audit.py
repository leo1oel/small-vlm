"""Attach local COCO instances to an existing materialized caption manifest."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--caption-manifest", type=Path, required=True)
    p.add_argument("--instances", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    base = json.loads(a.caption_manifest.read_text())
    coco = json.loads(a.instances.read_text())
    cats = {x["id"]: x["name"] for x in coco["categories"]}
    by = {}
    for x in coco["annotations"]:
        by.setdefault(x["image_id"], []).append(x)
    for s in base["samples"]:
        cid = int(s["key"].split("-")[-1])
        s["regions"] = [
            {
                "category": cats[x["category_id"]],
                "aliases": [cats[x["category_id"]], cats[x["category_id"]] + "s"],
                "bbox": x["bbox"],
                "segmentation": x.get("segmentation"),
                "annotation_id": x["id"],
            }
            for x in by.get(cid, [])
            if not x.get("iscrowd")
        ]
    base["provenance"] = {
        "caption_manifest": str(a.caption_manifest.resolve()),
        "instances": str(a.instances.resolve()),
        "note": "No overfit-set overlap is implied; use a separate manifest for its 12 images.",
    }
    a.output.write_text(json.dumps(base, indent=2) + "\n")


if __name__ == "__main__":
    main()
