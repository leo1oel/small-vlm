"""Collect one terminal prescribed SMA66 comparator, public files only.

Read-only on Merlin. No scheduler, credential, private-log, or worker writes.
Existing local captures are exclusive; interrupted captures must be reconciled.
"""
import argparse
import base64
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, '/tmp/small-vlm-sma65-20261108/a01')
from collect_completed_eval_once import REMOTE, receive

HEAD = '9acf895ea5568ef2976b2d59b98e28cb93f0d538'
ARMS = ('n-none-s42', 'x-none-s42')
BASE = {'coco1000.json', 'recap256.jsonl', 'recap256.header.json',
        'geometry.json', 'centroid_probe.json', 'tier_a.json'} | {
    'likelihood/' + task + suffix
    for task in ('pope', 'sugarcrepe', 'imagenet100_zeroshot')
    for suffix in ('.json', '.jsonl')}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def archive_identities(package, arm):
    assert arm in ARMS
    root = package / 'accepted' / arm / 'judge'
    expected = {}
    for path in sorted(root.rglob('*')):
        if path.is_file():
            assert not path.is_symlink()
            relative = path.relative_to(root)
            assert relative.parts[0] in ('pass-1', 'pass-2', 'pass-3')
            assert '.private.' not in path.name
            raw = path.read_bytes()
            expected['judge/' + relative.as_posix()] = {'bytes': len(raw), 'sha256': sha(raw)}
    assert expected and {n.split('/')[1] for n in expected} == {'pass-1', 'pass-2', 'pass-3'}
    return expected


def check(config, completion, validation, processor, archived):
    assert config['experiment'] == '2026-11-07-thesis-controls'
    assert config['head'] == HEAD and config['kind'] == 'comparator'
    assert config['arm'] in ARMS and config['seed'] == 42
    assert config['parts'] == ['scores'] and config['self_distill_path'] == 'single'
    assert completion['status'] == 'passed' and completion['exit_code'] == 0
    assert completion['head'] == validation['head'] == HEAD
    assert completion['arm'] == validation['arm'] == config['arm']
    assert validation['status'] == 'passed' and validation['self_distill_path'] == 'single'
    assert validation['coco_images'] == 1000 and validation['recap_images'] == 256
    assert validation['likelihood_items'] == {'pope': 9000, 'sugarcrepe': 7511,
                                             'imagenet100_zeroshot': 1000}
    assert validation['captions'] == validation['pending_judge_passes'] == 0
    assert validation['reused_judge_passes'] == 3
    assert processor['status'] == 'passed' and processor['original_parameters_equal'] is True
    assert isinstance(validation['period_free_top1'], (float, int))
    assert math.isfinite(validation['period_free_top1']) and 0 <= validation['period_free_top1'] <= 1
    caption, recap = validation['caption_anchor'], validation['scoring_anchor']
    assert caption['tolerance_nats_per_image'] == 1e-4 and recap['tolerance_nats'] == 0.001
    assert set(caption['max_abs']) == {'correct', 'shuffled', 'blank'}
    assert all(math.isfinite(v) and v >= 0 for v in caption['max_abs'].values())
    assert math.isfinite(recap['absolute_difference']) and recap['absolute_difference'] >= 0
    for anchor, maximum, tolerance in ((caption, max(caption['max_abs'].values()), 1e-4),
                                       (recap, recap['absolute_difference'], 0.001)):
        assert anchor['status'] == ('passed' if maximum <= tolerance else 'miss')
    assert validation['needs_anchor_report'] == (caption['status'] != 'passed' or recap['status'] != 'passed')
    assert validation['anchor_miss_policy'] == 'Report miss; within-merlin contrasts stand'
    expected = {}
    for item in validation['files']:
        relative = Path(item['path']).relative_to(config['eval_dir'])
        assert '..' not in relative.parts and not relative.is_absolute()
        name = relative.as_posix()
        assert name in BASE or name in archived
        assert name not in expected and 0 <= item['bytes'] < 128 * 1024 * 1024
        assert re.fullmatch('[0-9a-f]{64}', item['sha256'])
        if name in archived:
            assert {k: item[k] for k in ('bytes', 'sha256')} == archived[name]
        expected[name] = item
    assert set(expected) == BASE | set(archived)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('--observation', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).parent
    package = root / 'comparator-evaluation-a19'
    stem = 'comparator-' + args.arm + '-a19'
    cfg_path = package / 'configs' / (stem + '.json')
    manifest = package / 'manifests' / (stem + '.yaml')
    config = json.loads(cfg_path.read_text())
    submitted = json.loads((root / 'submissions/comparator-a19' / args.arm / 'submission.json').read_text())
    receipt = submitted['receipt']
    assert submitted['status'] == 'submitted' and submitted['control'] == config['control']
    assert sha(cfg_path.read_bytes()) == receipt['config_sha256']
    assert sha(manifest.read_bytes()) == receipt['manifest_sha256']
    observed = args.observation.resolve()
    assert observed.is_relative_to((root / 'current-closeout-observations').resolve())
    assert observed.name == receipt['job_id']
    evidence = {n: (observed / n).read_bytes() for n in
                ('completion.json', 'evaluation-validation.json', 'processor-validation.json')}
    completion, validation, processor = (json.loads(evidence[n]) for n in
                ('completion.json', 'evaluation-validation.json', 'processor-validation.json'))
    expected = check(config, completion, validation, processor, archive_identities(package, args.arm))
    destination = root / 'completed-comparators' / stem
    destination.mkdir(parents=True, exist_ok=False)
    for name, raw in evidence.items():
        (destination / name).write_bytes(raw)
    request = dict(config=config, job_id=receipt['job_id'], config_sha256=receipt['config_sha256'],
                   manifest_sha256=receipt['manifest_sha256'], expected=expected,
                   evidence_sha256={n: sha(raw) for n, raw in evidence.items()})
    (destination / 'request.json').write_text(json.dumps(request, indent=2) + '\n')
    command = "python3 -u -c 'import base64;exec(base64.b64decode(\"" + base64.b64encode(REMOTE.encode()).decode() + "\"))'"
    result = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '63662', command],
                            input=json.dumps(request), text=True, capture_output=True, timeout=240)
    (destination / 'transport.json').write_text(json.dumps(dict(exit_code=result.returncode,
        stderr_sha256=sha(result.stderr.encode()), stdout_sha256=sha(result.stdout.encode()))) + '\n')
    rows = [receive(json.loads(line), destination / 'outputs', expected) for line in result.stdout.splitlines()]
    passed = result.returncode == 0 and len(rows) == len(expected) and {r['name'] for r in rows} == set(expected)
    report = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  status='passed' if passed else 'incomplete', head=HEAD, kind='comparator', arm=args.arm,
                  job_id=receipt['job_id'], files=rows, evidence_sha256=request['evidence_sha256'],
                  caption_anchor=validation['caption_anchor'], scoring_anchor=validation['scoring_anchor'],
                  needs_anchor_report=validation['needs_anchor_report'], period_free_top1=validation['period_free_top1'],
                  saved_judge_passes_preserved=3, primary_judge_pass=1, new_judge_calls=0,
                  native_queries=0, scheduler_mutations=0, worker_mutations=0, scientific_acceptance=False)
    (destination / 'collection.json').write_text(json.dumps(report, indent=2) + '\n')
    assert passed, 'Incomplete public capture; preserve and reconcile'
    print(json.dumps(dict(status='passed', capture=str(destination), files=len(rows),
                          bytes=sum(r['bytes'] for r in rows), needs_anchor_report=report['needs_anchor_report'])))


if __name__ == '__main__':
    main()
