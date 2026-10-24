"""Compose an immutable local CAPEval view from two verified caches."""
from pathlib import Path


def compose(basic, extra, target):
    basic, extra, target = Path(basic), Path(extra), Path(target)
    links = {
        'CAPEval/capeval': extra / 'capeval',
        'CAPEval/data/gt_caption.jsonl': extra / 'data/gt_caption.jsonl',
        'CAPEval/data/checklist.jsonl': basic / 'CAPEval/data/checklist.jsonl',
        'CAPEval/data/image': basic / 'CAPEval/data/image',
    }
    assert all(p.exists() for p in links.values()), 'missing dependency'
    assert (links['CAPEval/capeval'] / 'metrics/aggregate.py').is_file()
    target.mkdir()
    for rel, source in links.items():
        p = target / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.symlink_to(source, target_is_directory=source.is_dir())
    return target
