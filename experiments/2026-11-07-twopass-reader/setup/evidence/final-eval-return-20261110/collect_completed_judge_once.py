"""Read-only capture of one completed prescribed SMA65 final judge.

Requires the already verified pre-judge GPU capture. Only tier_a.json may change;
every other GPU result remains bound to its original full byte/SHA identity.
No scheduler calls, credentials, private logs, or new scientific work.
"""
import argparse
import base64
import datetime
import json
from pathlib import Path
import subprocess

from collect_completed_eval_once import SCIENCE, expected_names, receive, sha


def expected_judge_names():
    return {'tier_a.json'} | {
        f'judge/pass-{i}/{name}'
        for i in (1, 2, 3)
        for name in ('judge_metadata.json', 'verdicts.jsonl',
                     'judge_errors.json', 'metrics.json')
    }


def selected_judge(label):
    assert label in ('n-twopass-s42-twopass', 'n-twopass-sep-s42-twopass')
    from closeout_selection import select
    return select('final-judge-a02', 'judge-' + label + '-a02')


def checked_inputs(config, completion, validation, gpu_collection):
    assert config['head'] == SCIENCE and config['kind'] == 'tier-a-judge'
    assert config['arm'] in ('n-twopass-s42-twopass', 'n-twopass-sep-s42-twopass')
    assert (config['gpus'], config['passes'], config['limit']) == (0, 3, 0)
    assert completion['status'] == 'passed' and completion['exit_code'] == 0
    assert completion['head'] == validation['head'] == SCIENCE
    assert validation['status'] == 'passed' and validation['arm'] == config['arm']
    assert (validation['samples'], validation['passes']) == (300, 3)
    assert gpu_collection['status'] == 'passed' and gpu_collection['head'] == SCIENCE
    assert gpu_collection['profile'] == 'final' and gpu_collection['step'] == 22667
    assert config['arm'] == gpu_collection['arm'] + '-s42-twopass'
    original = {v['name']: v for v in gpu_collection['files']}
    assert len(gpu_collection['files']) == 13 and set(original) == expected_names('final')
    assert validation['captions_sha256'] == original['capeval-captions.json']['sha256']
    current = {}
    for entry in validation['files']:
        name = str(Path(entry['path']).relative_to(config['eval_dir']))
        assert name in expected_judge_names() and name not in current
        assert 0 <= entry['bytes'] < 128 * 1024 * 1024
        assert len(entry['sha256']) == 64 and set(entry['sha256']) <= set('0123456789abcdef')
        current[name] = entry
    assert set(current) == expected_judge_names()
    combined = {name: entry for name, entry in original.items() if name != 'tier_a.json'}
    combined.update(current)
    assert len(combined) == 25
    return combined


REMOTE = r'''
import base64,gzip,hashlib,json,sys
from pathlib import Path
x=json.load(sys.stdin);c=x['config'];W=Path(c['control'])/'worker';E=Path(c['eval_dir'])
sha=lambda raw:hashlib.sha256(raw).hexdigest()
stamp=lambda p:(p.stat().st_dev,p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ctime_ns,p.stat().st_mode)
for name,digest in x['evidence_sha256'].items():
 p=W/name;assert p.is_file() and not p.is_symlink() and sha(p.read_bytes())==digest
completion=json.loads((W/'completion.json').read_text());validation=json.loads((W/'judge-validation.json').read_text())
assert completion['status']=='passed' and completion['exit_code']==0 and completion['head']==c['head']
assert validation['status']=='passed' and validation['arm']==c['arm'] and validation['samples']==300 and validation['passes']==3
assert sha((E/'capeval-captions.json').read_bytes())==validation['captions_sha256']
submission=json.loads((W.parent/'submission.json').read_text())
assert submission['job_id']==x['job_id'] and submission['config_sha256']==x['config_sha256'] and submission['manifest_sha256']==x['manifest_sha256']
for name,identity in sorted(x['expected'].items()):
 p=E/name;assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(E.resolve())
 before=stamp(p);assert before[2]==identity['bytes'];raw=p.read_bytes();assert stamp(p)==before
 assert len(raw)==identity['bytes'] and sha(raw)==identity['sha256']
 packed=gzip.compress(raw,compresslevel=1,mtime=0)
 print(json.dumps(dict(name=name,source=str(p),bytes=len(raw),sha256=sha(raw),source_stat=before,transport_bytes=len(packed),transport_sha256=sha(packed),data=base64.b64encode(packed).decode())),flush=True)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label', choices=('n-twopass-s42-twopass', 'n-twopass-sep-s42-twopass'))
    parser.add_argument('--observation', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).parent
    folder, stem = selected_judge(args.label)
    package = root / folder
    config_path = package / 'configs' / (stem + '.json')
    manifest_path = package / 'manifests' / (stem + '.yaml')
    config = json.loads(config_path.read_text())
    submission = json.loads((root / 'submissions/final-judge-a02' / stem / 'submission.json').read_text())
    receipt = submission['receipt']
    assert submission['status'] == 'submitted'
    assert sha(config_path.read_bytes()) == receipt['config_sha256']
    assert sha(manifest_path.read_bytes()) == receipt['manifest_sha256']
    observed = args.observation.resolve()
    assert observed.is_relative_to((root / 'current-closeout-observations').resolve())
    assert observed.name == receipt['job_id']
    evidence = {name: (observed / name).read_bytes()
                for name in ('completion.json', 'judge-validation.json')}
    arm = args.label.removesuffix('-s42-twopass')
    gpu_capture = root / 'completed-evaluations' / ('eval-' + arm + '-final-22667-a02')
    gpu_raw = (gpu_capture / 'collection.json').read_bytes()
    gpu_collection = json.loads(gpu_raw)
    expected = checked_inputs(config, json.loads(evidence['completion.json']),
                              json.loads(evidence['judge-validation.json']), gpu_collection)
    for entry in gpu_collection['files']:
        raw = (gpu_capture / 'outputs' / entry['name']).read_bytes()
        assert len(raw) == entry['bytes'] and sha(raw) == entry['sha256']
    destination = root / 'completed-judges' / stem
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
    rows = [receive(json.loads(line), destination / 'outputs', expected)
            for line in result.stdout.splitlines()]
    passed = result.returncode == 0 and len(rows) == len(expected) and {v['name'] for v in rows} == set(expected)
    report = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), status='passed' if passed else 'incomplete',
                  head=config['head'], arm=config['arm'], job_id=receipt['job_id'], files=rows,
                  evidence_sha256=request['evidence_sha256'], gpu_capture_sha256=sha(gpu_raw),
                  tier_a_replaced_by_completed_judge_summary=True, other_gpu_outputs_unchanged=True,
                  native_queries=0, scheduler_mutations=0, worker_mutations=0, scientific_acceptance=False)
    (destination / 'collection.json').write_text(json.dumps(report, indent=2) + '\n')
    assert passed, 'Incomplete public collection; preserve and reconcile'
    print(json.dumps(dict(status='passed', capture=str(destination), files=len(rows),
                          bytes=sum(v['bytes'] for v in rows), scientific_acceptance=False)))


if __name__ == '__main__':
    main()
