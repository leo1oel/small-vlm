"""Observe actual, unretired SMA65/66 nested submissions. Never submit."""
import argparse
import base64
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
from closeout_identity import assert_identity

ROOTS = {
    '65': (Path('/tmp/small-vlm-sma65-20261108/a01'),
           '2026-11-07-twopass-reader', '16c9545e2cf2d8aaddb06c108df1efe47bf97608'),
    '66': (Path('/tmp/small-vlm-sma66-20261109/a01'),
           '2026-11-07-thesis-controls', '9acf895ea5568ef2976b2d59b98e28cb93f0d538'),
}
TERMINAL = {'failed', 'succeeded', 'success', 'completed', 'finished', 'stopped',
            'cancelled', 'canceled', 'killed', 'terminated'}


def current_registry(experiment, closeouts):
    registry = dict(closeouts)
    if experiment == '66':
        arms = ('n-twopass-rsep', 'n-reader-joint', 'n-none-twopass')
        for group, folder, prefix, suffix in (
                ('training-a02', 'new-arm-training-a02', 'smoke-', '-a02'),
                ('smoke-eval-a03', 'smoke-evaluation-a03', 'smoke-eval-', '-a03'),
                ('smoke-judge-a04', 'smoke-judge-a04', 'judge-', '-a04'),
                ('formal-a05', 'formal-training-a05', 'train-', '-a05')):
            registry[group] = (folder, {arm: prefix + arm + suffix for arm in arms})
        registry['comparator-a07'] = ('comparator-evaluation-a07', {
            arm: 'comparator-' + arm + '-a07'
            for arm in ('n-reader-s42', 'n-none-s42', 'x-none-s42')})
        registry['comparator-a19'] = ('comparator-evaluation-a19', {
            arm: 'comparator-' + arm + '-a19'
            for arm in ('n-none-s42', 'x-none-s42')})
    return registry


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def native_terminal(native):
    return bool(native) and any(str(native.get(k, '')).lower() in TERMINAL
                                for k in ('status', 'arnold_trial_status'))


def discover(root, experiment, head, mapping, retired):
    jobs = []
    for path in sorted((root / 'submissions').glob('*/*/submission.json')):
        kind, receipt_name = path.parent.parent.name, path.parent.name
        assert kind in mapping and receipt_name in mapping[kind][1], 'Unregistered current submission'
        names = mapping[kind][1]
        stem = names[receipt_name] if isinstance(names, dict) else receipt_name
        folder = root / mapping[kind][0]
        cfg = folder / 'configs' / (stem + '.json')
        manifest = folder / 'manifests' / (stem + '.yaml')
        recorded = json.loads(path.read_text())
        assert recorded['status'] == 'submitted'
        receipt = recorded['receipt']
        jid = receipt['job_id']
        assert re.fullmatch('[0-9a-f]{16}', jid)
        assert receipt['config_sha256'] == sha(cfg.read_bytes())
        assert receipt['manifest_sha256'] == sha(manifest.read_bytes())
        config = json.loads(cfg.read_text())
        deployment_kind = 'return-a10' if experiment == '2026-11-07-thesis-controls' and kind == 'checkpoint-return-a10' else kind
        deployment = json.loads((root / ('deployment-' + deployment_kind + '.json')).read_text())
        assert_identity(config, experiment, head)
        assert recorded['control'] == config['control']
        assert Path(config['control']) == Path(deployment['setup']) / 'jobs' / stem
        if jid in retired:
            continue
        jobs.append(dict(job_id=jid, stem=stem, group=kind, kind=config['kind'],
                         arm=config.get('arm', stem), head=head, control=config['control'],
                         config_sha256=receipt['config_sha256'],
                         manifest_sha256=receipt['manifest_sha256'],
                         known_terminal=bool(recorded.get('completion')) or native_terminal(recorded.get('native'))))
    assert len({job['job_id'] for job in jobs}) == len(jobs), 'Duplicate actual job identity'
    return jobs


REMOTE = r'''
import base64,datetime,hashlib,json,subprocess,sys
from pathlib import Path

NAMES = ('start.json','phases.jsonl','completion.json','error-public.json',
 'runtime.json','runtime.log','worker-preflight.json','hardware.json',
 'checkpoint-progress.jsonl','checkpoint-local.json','staged-checkpoints.json',
 'models-cache.json','scores-cache.json','models-eval-cache.log','scores-cache.log',
 'models-eval-inputs-cache.json','scores-inputs-cache.json',
 'models-eval-inputs.log','scores-inputs.log',
 'judge-inputs.log','judge-cache.json','judge-validation.json','judge-exceptions.jsonl',
 'evaluation-validation.json','cost-validation.json','return-validation.json',
 'compare-validation.json','s-own-judge-anchor.json','inputs-verified.json',
 'processor-validation.json','scoring-exceptions.jsonl','probe-validation.json',
 'paired-input-validation.log','output-validation.log','imagenet65-validation.json',
 'shared-input-verification.json','public-protocol-fixture.json','config-load-validation.json',
 'training-gate.json','training-complete.json','checkpoint-inventory.json',
 'offline-config-preflight.json','cost-exceptions.jsonl')

def observe(job, query=subprocess.run):
    control=Path(job['control']);work=control/'worker';files={}
    paths={'submission.json':control/'submission.json'}
    paths.update({name:work/name for name in NAMES})
    if job['group'] in ('compare-a06','compare-a18','compare-a22'):
        paths.update({name:control/name for name in ('bootstrap-start.json','bootstrap-error-public.json','bootstrap-completion.json')})
    if job['kind'] in ('smoke','train'):
        arm=job['arm'];assert arm in ('n-twopass-rsep','n-reader-joint','n-none-twopass')
        for suffix in ('startup.jsonl','step1.json','post-warmup-gate.json',
                       'observed-metrics.jsonl','metrics.jsonl','stop.json'):
            name='train-'+arm+'-'+suffix;paths[name]=work/name
        name=arm+'-training-verification.json';paths[name]=work/name
    if job['kind']=='wandb-upload':
        assert job['arm']=='completed-formals'
        arms_by_head={'16c9545e2cf2d8aaddb06c108df1efe47bf97608':('n-twopass','n-twopass-sep'),'9acf895ea5568ef2976b2d59b98e28cb93f0d538':('n-twopass-rsep','n-reader-joint','n-none-twopass')}
        assert job['head'] in arms_by_head
        for name in ('native-uploader-compatibility.json','staged-records.json','record-progress.jsonl',
                     'upload-validation.json','wandb-error-public.json'):
            paths[name]=work/name
        for arm in arms_by_head[job['head']]:
            for suffix in ('sync-invoked.json','annotation-invoked.json','wandb-readback.json'):
                name=arm+'-'+suffix;paths[name]=work/name
    for name,path in paths.items():
        if not path.exists():continue
        raw=path.read_bytes();assert len(raw)<32*1024*1024
        files[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
    if 'submission.json' in files:
        sub=json.loads(base64.b64decode(files['submission.json']['base64']))
        assert sub['job_id']==job['job_id'] and sub['config_sha256']==job['config_sha256']
        assert sub['manifest_sha256']==job['manifest_sha256']
    if 'start.json' in files:
        start=json.loads(base64.b64decode(files['start.json']['base64']))
        if 'job_id' in start:assert start['job_id']==job['job_id']
        if 'head' in start:assert start['head']==job['head']
        if 'config_sha256' in start:assert start['config_sha256']==job['config_sha256']
    native=None
    if 'completion.json' not in files and not job['known_terminal']:
        p=query(['/usr/local/bin/mlx','job','get','--output','json',job['job_id']],capture_output=True,text=True,timeout=40)
        if p.returncode==0:
            data=json.JSONDecoder().raw_decode(p.stdout.lstrip())[0]['job_run']
            meta=data.get('meta') or {};meta=json.loads(meta) if isinstance(meta,str) else meta
            native={key:data.get(key,meta.get(key)) for key in ('status','arnold_trial_status','arnold_trial_id')}
        else:native=dict(query_exit=p.returncode)
    return dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),**job,files=files,native=native)

if __name__=='__main__':
    for job in json.load(sys.stdin)['jobs']:print(json.dumps(observe(job)),flush=True)
'''


def decode_files(files, directory):
    parsed, identities = {}, {}
    for name, value in files.items():
        assert name == Path(name).name and '.private.' not in name
        raw = base64.b64decode(value['base64'], validate=True)
        assert len(raw) == value['bytes'] and sha(raw) == value['sha256'], 'Public transfer integrity failure'
        with (directory / name).open('xb') as stream:
            stream.write(raw)
        identities[name] = {key: value[key] for key in ('bytes', 'sha256')}
        if name.endswith('.json'):
            parsed[name] = json.loads(raw)
        elif name.endswith('.jsonl'):
            rows = []
            lines = raw.splitlines(keepends=True)
            for index, line in enumerate(lines):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    assert index == len(lines) - 1 and not line.endswith(b'\n')
                    identities[name]['incomplete_tail_bytes'] = len(line)
            parsed[name] = rows
    return parsed, identities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=ROOTS)
    args = parser.parse_args()
    root, experiment, head = ROOTS[args.experiment]
    spec = importlib.util.spec_from_file_location('authorized_closeout_selection', root / 'closeout_selection.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    terminal_file = root / 'terminal-current-closeout.json'
    retired = json.loads(terminal_file.read_text()) if terminal_file.exists() else {}
    jobs = discover(root, experiment, head, current_registry(args.experiment, module.allowed()), retired)
    if not jobs:
        print(json.dumps(dict(experiment=experiment, actual_unretired_submissions=0,
                              native_queries=0, ssh_calls=0, worker_mutations=0)))
        return
    destination = root / 'current-closeout-observations' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    destination.mkdir(parents=True, exist_ok=False)
    code = "python3 -u -c 'import base64;exec(base64.b64decode(\"" + base64.b64encode(REMOTE.encode()).decode() + "\"))'"
    result = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '63662', code],
                            input=json.dumps(dict(jobs=jobs)), capture_output=True, text=True,
                            timeout=max(120, 50 * len(jobs)))
    (destination / 'transport.json').write_text(json.dumps(dict(exit_code=result.returncode,
        stderr_sha256=sha(result.stderr.encode()), stdout_sha256=sha(result.stdout.encode()))) + '\n')
    summaries = []
    for line in result.stdout.splitlines():
        row = json.loads(line)
        assert row['job_id'] in {job['job_id'] for job in jobs}
        directory = destination / row['job_id']
        directory.mkdir()
        parsed, identities = decode_files(row['files'], directory)
        completion = parsed.get('completion.json')
        if completion:
            retired[row['job_id']] = completion
        elif native_terminal(row['native']) or row['known_terminal']:
            retired[row['job_id']] = dict(native=row['native'], known_terminal=row['known_terminal'])
        phases = parsed.get('phases.jsonl', [])
        summary = {key: row[key] for key in ('at', 'job_id', 'stem', 'group', 'kind', 'arm', 'control', 'native')}
        summary.update(phase=phases[-1] if phases else None, completion=completion,
                       error=parsed.get('error-public.json'), files=identities)
        if row['kind'] == 'wandb-upload':
            summary.update(wandb_error=parsed.get('wandb-error-public.json'),
                           upload_validation=parsed.get('upload-validation.json'))
        if row['kind'] in ('smoke', 'train'):
            arm = row['arm']
            metrics = parsed.get('train-' + arm + '-metrics.jsonl', [])
            summary.update(last_metric=metrics[-1] if metrics else None,
                           step1=parsed.get('train-' + arm + '-step1.json'),
                           post_warmup_gate=parsed.get('train-' + arm + '-post-warmup-gate.json'),
                           stop=parsed.get('train-' + arm + '-stop.json'))
        summaries.append(summary)
        print(json.dumps({key: value for key, value in summary.items() if key != 'files'}), flush=True)
    (destination / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
    temporary = terminal_file.with_suffix('.tmp')
    temporary.write_text(json.dumps(retired, indent=2) + '\n')
    os.replace(temporary, terminal_file)
    assert result.returncode == 0 and len(summaries) == len(jobs), 'Incomplete observation; do not infer a worker failure'
    print(json.dumps(dict(observation=str(destination), terminal_jobs_retired=len(retired))))


if __name__ == '__main__':
    main()
