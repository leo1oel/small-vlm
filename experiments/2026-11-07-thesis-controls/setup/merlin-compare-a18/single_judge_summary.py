"""Summarize already saved pass-1 only with the approved statistics implementation."""
import copy
import hashlib
import json
from pathlib import Path
import sys

from contract import LABELS,LABELS66
from eval_stats import capeval_summary, load_judge_passes


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def primary(root):
    summaries, provenance = {}, {}
    for label in LABELS:
        directory = Path(root) / ('eval' if label in LABELS66 else 'eval65') / label
        passes = sorted(p.name for p in (directory / 'judge').glob('pass-*') if p.is_dir())
        assert passes == ['pass-1']
        source = directory / 'tier_a.json'
        raw = source.read_bytes()
        old = json.loads(raw)
        judge = load_judge_passes(directory / 'judge')
        assert judge['counts'].shape == (1, 300, 3) and len(set(judge['images'])) == 300
        result = capeval_summary(judge)
        assert result['n_passes'] == 1 and result['n_images'] == 300
        if 'captions' in old.get('capeval', {}):
            result['captions'] = copy.deepcopy(old['capeval']['captions'])
        current = copy.deepcopy(old)
        current['capeval'] = result
        assert {k: v for k, v in current.items() if k != 'capeval'} == {k: v for k, v in old.items() if k != 'capeval'}
        assert source.read_bytes() == raw
        summaries[label] = current
        provenance[label] = {
            'selected_pass': 1,
            'original_summary_sha256': digest(source),
            'original_summary_passes': old['capeval']['n_passes'],
            'selected_judge_files': [dict(name=str(p.relative_to(directory)), bytes=p.stat().st_size, sha256=digest(p))
                for p in sorted((directory / 'judge/pass-1').iterdir()) if p.is_file()],
            'non_capeval_fields_unchanged': True,
            'original_summary_unchanged': True,
        }
    return summaries, provenance


def main():
    root, output = map(Path, sys.argv[1:])
    summaries, provenance = primary(root)
    for name, value in [
        ('single-pass-summaries.json', {'protocol': 'owner-approved existing pass-1', 'owner_comment': 6759855593, 'arms': summaries}),
        ('single-pass-provenance.json', {'status': 'passed', 'passes': 1, 'selected_pass': 1, 'owner_comment': 6759855593,
            'judge_calls': 0, 'originals_unchanged': True, 'arms': provenance}),
    ]:
        with (output / name).open('x') as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write('\n')
    print(json.dumps({'status': 'passed', 'arms': len(summaries), 'judge_passes': 1, 'judge_calls': 0}))


if __name__ == '__main__':
    main()
