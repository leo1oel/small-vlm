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
            (s / 'a20-eval-observer/jobs' / ('eval-' + arm + '-final-22667-a20') / 'worker', 'evaluation-validation.json'),
            (s / 'a15-judge-single/jobs' / ('judge-' + label + '-a15') / 'worker', 'judge-validation.json'),
        ]
    for label in LABELS66[3:]:
        attempt, folder = ('a07', 'a07-comparator') if label == 'n-reader-s42' else ('a19', 'a19-comparator-observer')
        result[label] = [(s / (folder + '/jobs') / ('comparator-' + label + '-' + attempt) / 'worker', 'evaluation-validation.json')]
    result['eval65'] = [(s / 'a17-imagenet65-cache-binding/jobs/imagenet65-a17/worker', 'evaluation-validation.json')]
    return result


def dependency_paths(root):
    result = set()
    for label, entries in controls(root).items():
        for worker, name in entries:
            result.update((worker / 'completion.json', worker.parent / 'submission.json'))
            if label != 'n-reader-s42':
                result.add(worker / name)
    audit = Path(root) / 'setup' / ID / 'a22-compare-observer' / 'rce-posthoc'
    result.update((audit / 'collection.json', audit / 'posthoc-validation.json'))
    return result


def rce_report(root, worker, done, sub):
    audit = Path(root) / 'setup' / ID / 'a22-compare-observer' / 'rce-posthoc'
    record = json.loads((audit / 'collection.json').read_text())
    validation = json.loads((audit / 'posthoc-validation.json').read_text())
    assert done['status'] == 'failed' and done['exit_code'] == 2
    assert done['phase'] == 'validate' and done['child_exit_code'] == 1
    assert sub['job_id'] == record['original_job'] == 'd7ba3e4c108e5523'
    assert record['status'] == validation['status'] == 'passed'
    assert record['audit_type'] == 'labelled post-hoc observer audit'
    assert record['original_worker_status'] == 'failed'
    assert record['head'] == validation['head'] == done['head'] == sub['head'] == HEAD
    assert record['arm'] == validation['arm'] == 'n-reader-s42'
    assert record['saved_judge_passes_preserved'] == 3 and record['primary_judge_pass'] == 1
    assert record['new_inference'] == record['new_judge_calls'] == record['scheduler_calls'] == 0
    assert record['original_completion_sha256'] == sha(worker / 'completion.json')
    assert record['posthoc_validation_sha256'] == sha(audit / 'posthoc-validation.json')
    assert record['caption_anchor'] == validation['caption_anchor']
    assert record['scoring_anchor'] == validation['scoring_anchor']
    assert record['caption_anchor']['status'] == record['scoring_anchor']['status'] == 'passed'
    assert record['needs_anchor_report'] is False and validation['needs_anchor_report'] is False
    rows = record['files']; assert len(rows) == len({row['name'] for row in rows}) == 27
    expected = {}
    base = Path(root) / 'runs' / ID / 'eval/n-reader-s42'
    for row in rows:
        rel = PurePosixPath(row['name'])
        assert not rel.is_absolute() and '..' not in rel.parts
        assert str(base / rel) == row['source']
        assert isinstance(row['bytes'], int) and row['bytes'] >= 0
        assert re.fullmatch('[0-9a-f]{64}', row['sha256'])
        expected[row['name']] = row
    original_local = Path('/tmp/small-vlm-sma66-20261109/a01/rce-posthoc-audit-20261111/capture/outputs')
    for row in validation['files']:
        name = Path(row['path']).relative_to(original_local).as_posix()
        assert (row['bytes'], row['sha256']) == (expected[name]['bytes'], expected[name]['sha256'])
    result = dict(validation)
    result['files'] = [dict(path=row['source'], bytes=row['bytes'], sha256=row['sha256']) for row in rows]
    result['acceptance'] = 'labelled post-hoc observer audit; original worker failed'
    return result


def validate_dependencies(c):
    assert set(c['dependencies']) == {str(p) for p in dependency_paths(c['root'])}
    for path, digest in c['dependencies'].items():
        assert sha(path) == digest, 'dependency identity changed'
    reports = {}
    for label, entries in controls(c['root']).items():
        reports[label] = []
        for worker, name in entries:
            done = json.loads((worker / 'completion.json').read_text())
            sub = json.loads((worker.parent / 'submission.json').read_text())
            if label == 'n-reader-s42':
                v = rce_report(c['root'], worker, done, sub)
            else:
                v = json.loads((worker / name).read_text())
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
