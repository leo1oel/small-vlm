"""Observation-only contracts matching the approved native output format."""
import gzip
import json
from pathlib import Path


def recap_header(header, checkpoint, path):
    assert path in ('single', 'two_pass')
    assert header['checkpoint'] == str(checkpoint)
    # Native read_shock_score writes this field only for a non-default path.
    assert header.get('self_distill_path', 'single') == path
    assert header['dtype'] == 'fp32'


def judge_archive(directory):
    directory = Path(directory)
    assert {p.name for p in directory.glob('pass-*') if p.is_dir()} == {'pass-1', 'pass-2', 'pass-3'}
    previous = None
    for index in (1, 2, 3):
        root = directory / ('pass-' + str(index))
        candidates = [root / name for name in ('verdicts.jsonl', 'verdicts.jsonl.gz', 'evaluate.jsonl', 'evaluate.jsonl.gz')]
        path = next(p for p in candidates if p.is_file())
        raw = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines() if line]
        accepted = [row for row in rows if row.get('status') == 'ok']
        ids = [row['image_id'] for row in accepted]
        assert len(ids) == len(set(ids)) == 300
        assert previous is None or set(ids) == previous
        previous = set(ids)
        for row in accepted:
            values = [row[key] for key in ('yes1', 'no1', 'total1')]
            assert all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in values)
    return {'images': 300, 'passes': 3, 'count_shape': [3, 300, 3]}
