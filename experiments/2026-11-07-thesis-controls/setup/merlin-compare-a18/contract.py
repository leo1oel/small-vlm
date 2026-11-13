"""The prescribed SMA-66 CPU statistics, bound to ten completed evaluation jobs."""
import hashlib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath

HEAD = '9acf895ea5568ef2976b2d59b98e28cb93f0d538'
ID = '2026-11-07-thesis-controls'
LABELS66 = ['n-twopass-rsep-s42-twopass', 'n-reader-joint-s42',
            'n-none-twopass-s42-twopass', 'n-reader-s42', 'n-none-s42', 'x-none-s42']
LABELS65 = ['n-twopass-s42-twopass', 'n-twopass-sep-s42-twopass',
            'n-dist-s42', 'x-dist-s42', 'n-reader-sep-s42']
LABELS = LABELS66 + LABELS65


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def controls(root):
    s = Path(root) / 'setup' / ID
    result = {}
    for label in LABELS66[:3]:
        arm = label.removesuffix('-twopass').removesuffix('-s42')
        result[label] = [
            (s / 'a08-eval/jobs' / ('eval-' + arm + '-final-22667-a08') / 'worker', 'evaluation-validation.json'),
            (s / 'a15-judge-single/jobs' / ('judge-' + label + '-a15') / 'worker', 'judge-validation.json'),
        ]
    for label in LABELS66[3:]:
        result[label] = [(s / 'a07-comparator/jobs' / ('comparator-' + label + '-a07') / 'worker', 'evaluation-validation.json')]
    result['eval65'] = [(s / 'a17-imagenet65-cache-binding/jobs/imagenet65-a17/worker', 'evaluation-validation.json')]
    return result


def validate_dependencies(c):
    expected = {str(p) for entries in controls(c['root']).values() for w, name in entries
                for p in (w / 'completion.json', w / name, w.parent / 'submission.json')}
    assert set(c['dependencies']) == expected
    reports = {}
    for path, digest in c['dependencies'].items():
        assert sha(path) == digest, 'dependency identity changed'
    for label, entries in controls(c['root']).items():
        reports[label] = []
        for w, name in entries:
            done = json.loads((w / 'completion.json').read_text())
            v = json.loads((w / name).read_text())
            sub = json.loads((w.parent / 'submission.json').read_text())
            assert done['status'] == v['status'] == 'passed' and done['exit_code'] == 0
            assert done['head'] == v['head'] == sub['head'] == HEAD
            assert re.fullmatch('[0-9a-f]{16}', sub['job_id'])
            if label == 'eval65':
                assert set(v['paths']) == set(LABELS65)
                for key, row in v['paths'].items():
                    assert row['status'] == 'passed' and row['images'] == 1000 and row['originals_preserved'] is True
                    assert row['anchor_status'] in ('passed', 'miss-report-required')
                    assert row['output'] == str(Path(c['root']) / 'runs' / ID / 'eval65' / key)
            elif name == 'judge-validation.json':
                assert v['samples'] == 300 and v['passes'] == 1
            else:
                path = 'two_pass' if label.endswith('-twopass') else 'single'
                assert v['self_distill_path'] == path and v['coco_images'] == 1000 and v['recap_images'] == 256
                assert v['likelihood_items'] == {'pope': 9000, 'sugarcrepe': 7511, 'imagenet100_zeroshot': 1000}
                if label in LABELS66[3:]:
                    assert v['reused_judge_passes'] == 3 and v['pending_judge_passes'] == 0
            reports[label].append(v)
    return reports


def shape(c):
    assert c['head'] == HEAD and c['experiment'] == ID and c['approval_id'] == 6718977979
    assert c['kind'] == c['arm'] == 'compare' and c['labels'] == LABELS
    assert (c['gpus'], c['cpus'], c['memory_mib'], c['timeout_seconds']) == (0, 8, 64000, 28800)
    base = Path(c['root']) / 'runs' / ID
    assert c['eval_roots'] == {'eval': str(base / 'eval'), 'eval65': str(base / 'eval65')}
    assert Path(c['output']) == base / 'comparisons'


def validate_manifest(c, m):
    assert c['judge_protocol']=={'passes':1,'selected_pass':1,'owner_comment':6759855593}
    assert not any('/judge/pass-' in f['name'] and '/judge/pass-1/' not in f['name'] for f in m['files'])
    assert {f['label'] for f in m['files'] if '/judge/pass-1/verdicts.jsonl' in f['name']}==set(LABELS)
    assert m['labels'] == LABELS and {f['label'] for f in m['files']} == set(LABELS)
    assert len({f['name'] for f in m['files']}) == len(m['files'])
    assert sum(f['bytes'] for f in m['files']) <= 24 * (1 << 30)
    for f in m['files']:
        name = PurePosixPath(f['name']); label = f['label']
        group = 'eval' if label in LABELS66 else 'eval65'
        assert not name.is_absolute() and '..' not in name.parts
        assert len(name.parts) >= 3 and name.parts[:2] == (group, label)
        assert all(not x.startswith('.') and 'private' not in x.lower() for x in name.parts)
        assert Path(f['source']) == Path(c['eval_roots'][group]).parent / Path(*name.parts)
        assert 0 <= f['bytes'] <= 128 * (1 << 20)
        assert re.fullmatch('[0-9a-f]{64}', f['sha256'])
        assert len(f['source_stat']) == 6 and f['source_stat'][2] == f['bytes']


def validate(c, s):
    s = Path(s); repo = Path(c['repo']); shape(c)
    assert subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip() == HEAD
    assert not subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True).strip()
    assert sha(repo / 'uv.lock') == '47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
    for name, digest in c['sources'].items():
        assert sha(s / name) == digest
    for name, digest in c['code_sources'].items():
        assert sha(repo / name) == digest
    validate_dependencies(c)
    manifest = s / c['input_manifest']; assert sha(manifest) == c['input_manifest_sha256']
    m = json.loads(manifest.read_text()); validate_manifest(c, m)
    return m
