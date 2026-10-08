"""Join two completed CAPEval runs by image and exact checklist item, not row order."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_rows(path):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["image_id"]
        if key in rows or row["status"] != "ok":
            raise ValueError(f"duplicate or failed image: {key}")
        items = {x["item_index"]: x for x in row["checklist_items"]}
        verdicts = {x["item_index"]: x for x in row["gt_verdicts"]}
        if (
            len(items) != len(row["checklist_items"])
            or len(verdicts) != len(row["gt_verdicts"])
            or items.keys() != verdicts.keys()
        ):
            raise ValueError(f"invalid checklist indices: {key}")
        counts = Counter(x["verdict"] for x in verdicts.values())
        if set(counts) - {"yes", "no", "not_mentioned"}:
            raise ValueError(f"invalid verdict: {key}")
        if any(
            counts[v] != row[k]
            for v, k in [("yes", "yes1"), ("no", "no1"), ("not_mentioned", "not_mentioned1")]
        ):
            raise ValueError(f"aggregate/verdict mismatch: {key}")
        rows[key] = (row, items, verdicts)
    return rows


def compare(native, external):
    if native.keys() != external.keys():
        raise ValueError("image sets differ; do not compare partial runs")
    transitions = Counter()
    by_tag = defaultdict(Counter)
    by_domain = defaultdict(Counter)
    by_type = defaultdict(Counter)
    images = []
    for key in sorted(native):
        n, items, nv = native[key]
        e, ei, ev = external[key]
        if items != ei or n["domain"] != e["domain"]:
            raise ValueError(f"checklist or domain mismatch: {key}")
        external_wins, native_wins = [], []
        for index, item in sorted(items.items()):
            a, b = nv[index]["verdict"], ev[index]["verdict"]
            transition = f"{a}->{b}"
            transitions[transition] += 1
            by_tag[item["tag"]][transition] += 1
            by_domain[n["domain"]][transition] += 1
            by_type[item["checklist_type"]][transition] += 1
            if (a == "yes") != (b == "yes"):
                fact = {**item, "native": nv[index], "external": ev[index]}
                (external_wins if b == "yes" else native_wins).append(fact)
        images.append(
            {
                "image_id": key,
                "domain": n["domain"],
                "native_counts": [n["yes1"], n["no1"], n["not_mentioned1"]],
                "external_counts": [e["yes1"], e["no1"], e["not_mentioned1"]],
                "native_words": len(n["caption"].split()),
                "external_words": len(e["caption"].split()),
                "native_opening": n["caption"].split("\n")[0],
                "external_opening": e["caption"].split("\n")[0],
                "net_external_correct": len(external_wins) - len(native_wins),
                "external_only_correct": external_wins,
                "native_only_correct": native_wins,
            }
        )
    return {
        "num_images": len(images),
        "num_facts": sum(transitions.values()),
        "transition_direction": "native->external",
        "transitions": transitions,
        "by_tag": dict(by_tag),
        "by_domain": dict(by_domain),
        "by_checklist_type": dict(by_type),
        "images": images,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True, help="completed evaluate.jsonl")
    parser.add_argument("--external", type=Path, required=True, help="completed evaluate.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(load_rows(args.native), load_rows(args.external))
    result["sources"] = {
        "native": str(args.native.resolve()),
        "external": str(args.external.resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: result[k] for k in ["num_images", "num_facts", "transitions"]}, indent=2))


if __name__ == "__main__":
    main()
