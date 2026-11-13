"""Capture one terminal SMA66 evaluation's public results, with full SHA checks.

Read-only on Merlin: no scheduler, credentials, private logs, or scientific work.
The local capture is exclusive and preserves an incomplete transfer for diagnosis.
Run before a final judge changes tier_a.json; judge results are a later snapshot.
"""
import argparse
import base64
import datetime
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

SCIENCE = '9acf895ea5568ef2976b2d59b98e28cb93f0d538'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def expected_names(profile, arm):
    assert arm in ('n-twopass-rsep', 'n-reader-joint', 'n-none-twopass')
    assert profile in ('final', 'milestone', 'single-diagnostic')
    names = {'coco1000.json', 'tier_a.json'}
    if profile != 'single-diagnostic':
        names.update(('recap256.jsonl', 'recap256.header.json'))
    if profile == 'final':
        names.update(('capeval-captions.json', 'capeval-captions.metadata.json',
                      'capeval-caption-stats.json'))
        for task in ('pope', 'sugarcrepe', 'imagenet100_zeroshot'):
            names.update(('likelihood/' + task + '.json', 'likelihood/' + task + '.jsonl'))
    if arm == 'n-reader-joint':
        assert profile != 'single-diagnostic'
        names.update(('geometry.json', 'centroid_probe.json'))
    return names


def check_evidence(config, completion, validation):
    assert config['head'] == SCIENCE and config['seed'] == 42
    assert config['kind'] == 'posttrain-eval'
    assert config['arm'] in ('n-twopass-rsep', 'n-reader-joint', 'n-none-twopass')
    assert completion['status'] == 'passed' and completion['exit_code'] == 0
    assert completion['head'] == validation['head'] == config['head']
    assert completion['arm'] == validation['arm'] == config['arm']
    assert validation['status'] == 'passed'
    assert config['experiment'] == '2026-11-07-thesis-controls'
    assert config['step'] in ((1000, 2500, 5000, 10000) if config['profile'] == 'milestone' else (22667,))
    path = 'single' if config['arm'] == 'n-reader-joint' or config['profile'] == 'single-diagnostic' else 'two_pass'
    assert config['self_distill_path'] == path
    assert validation['geometry_and_centroid'] == (config['arm'] == 'n-reader-joint')
    assert validation['pending_judge_passes'] == (1 if config['profile'] == 'final' else 0)
    for key in ('profile', 'step', 'self_distill_path'):
        assert validation[key] == config[key]
    assert validation['coco_images'] == 1000
    assert validation['recap_images'] == (0 if config['profile'] == 'single-diagnostic' else 256)
    assert validation['caption_count'] == (300 if config['profile'] == 'final' else 0)
    if config['profile'] == 'final':
        assert validation['likelihood_items'] == {'pope': 9000, 'sugarcrepe': 7511,
                                                 'imagenet100_zeroshot': 1000}
    directory = Path(config['eval_dir'])
    names = []
    for entry in validation['files']:
        name = str(Path(entry['path']).relative_to(directory))
        assert name in expected_names(config['profile'], config['arm'])
        assert entry['bytes'] >= 0 and entry['bytes'] < 128 * 1024 * 1024
        assert len(entry['sha256']) == 64 and set(entry['sha256']) <= set('0123456789abcdef')
        names.append(name)
    assert len(names) == len(set(names)) and set(names) == expected_names(config['profile'], config['arm'])


def receive(row, destination, expected):
    assert row['name'] in expected, 'Unapproved public result name'
    identity = expected[row['name']]
    assert row['bytes'] == identity['bytes'] and row['sha256'] == identity['sha256']
    packed = base64.b64decode(row['data'], validate=True)
    assert len(packed) == row['transport_bytes'] and sha(packed) == row['transport_sha256']
    raw = gzip.decompress(packed)
    assert len(raw) == identity['bytes'] and sha(raw) == identity['sha256']
    target = destination / row['name']
    assert target.resolve().is_relative_to(destination.resolve())
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as stream:
        stream.write(raw)
    return {key: value for key, value in row.items() if key != 'data'}


REMOTE = r'''
import base64,gzip,hashlib,json,sys
from pathlib import Path
x=json.load(sys.stdin);c=x['config'];W=Path(c['control'])/'worker';E=Path(c['eval_dir'])
sha=lambda raw:hashlib.sha256(raw).hexdigest()
stamp=lambda p:(p.stat().st_dev,p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ctime_ns,p.stat().st_mode)
for name,digest in x['evidence_sha256'].items():
 p=W/name;assert p.is_file() and not p.is_symlink() and sha(p.read_bytes())==digest
completion=json.loads((W/'completion.json').read_text());validation=json.loads((W/'evaluation-validation.json').read_text())
assert completion['status']=='passed' and completion['exit_code']==0 and completion['head']==c['head']
assert completion['arm']==validation['arm']==c['arm'] and validation['status']=='passed'
submission=json.loads((W.parent/'submission.json').read_text())
assert submission['job_id']==x['job_id'] and submission['config_sha256']==x['config_sha256'] and submission['manifest_sha256']==x['manifest_sha256']
assert {str(Path(v['path']).relative_to(E)):v['sha256'] for v in validation['files']}=={n:f['sha256'] for n,f in x['expected'].items()}
for name,identity in sorted(x['expected'].items()):
 p=E/name;assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(E.resolve())
 before=stamp(p);assert before[2]==identity['bytes'];raw=p.read_bytes();assert stamp(p)==before
 assert len(raw)==identity['bytes'] and sha(raw)==identity['sha256']
 packed=gzip.compress(raw,compresslevel=1,mtime=0)
 print(json.dumps(dict(name=name,source=str(p),bytes=len(raw),sha256=sha(raw),source_stat=before,transport_bytes=len(packed),transport_sha256=sha(packed),data=base64.b64encode(packed).decode())),flush=True)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stem')
    parser.add_argument('--observation', required=True, type=Path)
    args = parser.parse_args()
    from closeout_selection import select
    root = Path(__file__).parent
    folder, stem = select('posteval-a20', args.stem)
    package = root / folder
    config_path = package / 'configs' / (stem + '.json')
    manifest_path = package / 'manifests' / (stem + '.yaml')
    config = json.loads(config_path.read_text())
    submission = json.loads((root / 'submissions/posteval-a20' / args.stem / 'submission.json').read_text())
    receipt = submission['receipt']
    assert submission['status'] == 'submitted'
    assert sha(config_path.read_bytes()) == receipt['config_sha256']
    assert sha(manifest_path.read_bytes()) == receipt['manifest_sha256']
    observed = args.observation.resolve()
    assert observed.is_relative_to((root / 'current-closeout-observations').resolve())
    assert observed.name == receipt['job_id']
    evidence = {name: (observed / name).read_bytes()
                for name in ('completion.json', 'evaluation-validation.json', 'processor-validation.json')}
    completion = json.loads(evidence['completion.json'])
    validation = json.loads(evidence['evaluation-validation.json'])
    processor = json.loads(evidence['processor-validation.json'])
    check_evidence(config, completion, validation)
    assert processor['status'] == 'passed' and processor['original_parameters_equal'] is True
    expected = {str(Path(f['path']).relative_to(config['eval_dir'])): f for f in validation['files']}
    destination = root / 'completed-evaluations' / stem
    destination.mkdir(parents=True, exist_ok=False)
    for name, raw in evidence.items():
        (destination / name).write_bytes(raw)
    request = dict(config=config, job_id=receipt['job_id'], config_sha256=receipt['config_sha256'],
                   manifest_sha256=receipt['manifest_sha256'], expected=expected,
                   evidence_sha256={name: sha(raw) for name, raw in evidence.items()})
    (destination / 'request.json').write_text(json.dumps(request, indent=2) + '\n')
    command = "python3 -u -c 'import base64;exec(base64.b64decode(\"" + base64.b64encode(REMOTE.encode()).decode() + "\"))'"
    result = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '63662', command],
                            input=json.dumps(request), text=True, capture_output=True, timeout=240)
    (destination / 'transport.json').write_text(json.dumps(dict(exit_code=result.returncode,
        stderr_sha256=sha(result.stderr.encode()), stdout_sha256=sha(result.stdout.encode()))) + '\n')
    rows = []
    for line in result.stdout.splitlines():
        rows.append(receive(json.loads(line), destination / 'outputs', expected))
    passed = result.returncode == 0 and len(rows) == len(expected) and {v['name'] for v in rows} == set(expected)
    report = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), status='passed' if passed else 'incomplete',
                  head=config['head'], arm=config['arm'], profile=config['profile'], step=config['step'],
                  job_id=receipt['job_id'], files=rows, evidence_sha256=request['evidence_sha256'],
                  native_queries=0, scheduler_mutations=0, worker_mutations=0,
                  scientific_acceptance=False, pending_judge_passes=validation['pending_judge_passes'])
    (destination / 'collection.json').write_text(json.dumps(report, indent=2) + '\n')
    assert passed, 'Incomplete public collection; preserve and reconcile'
    print(json.dumps(dict(status='passed', capture=str(destination), files=len(rows),
                          bytes=sum(v['bytes'] for v in rows), pending_judge_passes=report['pending_judge_passes'])))


if __name__ == '__main__':
    main()
