"""One-shot CPU Hub benchmark submission, gated by exclusion preparation."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    with Path(p).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')


def gates(cfg, setup):
    assert cfg['pr'] == 80 and cfg['kind'] == 'stream-benchmark'
    assert cfg['head'] == 'ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce'
    assert subprocess.check_output(['git','-C',cfg['repo'],'rev-parse','HEAD'],text=True).strip() == cfg['head']
    assert not subprocess.check_output(['git','-C',cfg['repo'],'status','--porcelain'],text=True).strip()
    assert sha(Path(cfg['repo'])/'uv.lock') == '47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
    for name, digest in cfg['sources'].items():
        assert sha(setup / name) == digest
    stage = Path(cfg['preparation_completion'])
    assert sha(stage) == cfg['preparation_completion_sha256']
    result = json.loads(stage.read_text())
    assert result['status'] == 'passed' and result['exit_code'] == 0 and result['head'] == cfg['head']
    inputs = json.loads((setup/'exclusion-inputs.json').read_text())['files']
    item = next(x for x in inputs if x['relative'].endswith('/manifest.json'))
    assert sha(item['source']) == item['sha256']
    manifest = json.loads(Path(item['source']).read_text())
    assert manifest['sha256'] == cfg['exclusion_sha256'] and manifest['count'] == 7004909
    assert all(v['failed'] == 0 for v in manifest['inputs'].values())


def submit(config):
    config = Path(config); setup = config.parent.parent
    cfg = json.loads(config.read_text())
    gates(cfg, setup)
    manifest = setup / 'manifests' / (config.stem + '.yaml')
    m = json.loads(manifest.read_text())
    roles = m['jobDefVersion']['resource']['arnoldConfig']['roles']
    assert len(roles) == 1 and roles[0]['num'] == 1
    assert roles[0]['gpu'] == cfg['gpus'] == 0 and not roles[0].get('gpuv')
    assert roles[0]['cpu'] == cfg['cpus'] == 8 and roles[0]['memory'] == 48000
    expected = 'set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 7200s /usr/bin/python3 ' + str(setup / 'worker.py') + ' ' + str(config) + '\n'
    assert cfg['timeout_seconds'] == 7100 and m['jobRunParams']['entrypointFullScript'] == expected
    assert not (setup / 'STOP').exists() and not (setup.parents[1] / 'STOP').exists()
    control = Path(cfg['control']); control.mkdir(parents=True, exist_ok=False)
    write(control / 'submit-invoked.json', dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), config_sha256=sha(config), manifest_sha256=sha(manifest)))
    try:
        r = subprocess.run(['/usr/local/bin/mlx','job','submitv2','--path',str(manifest)],capture_output=True,text=True,timeout=180)
    except BaseException as e:
        write(control / 'submission-unknown.json',dict(error_class=type(e).__name__,action='Reconcile; never retry blindly.'))
        raise RuntimeError('unknown submission outcome') from None
    raw = r.stdout + r.stderr; ids = set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',raw))
    if len(ids) != 1:
        write(control / 'submission-unknown.json',dict(cli_exit_code=r.returncode,candidate_ids=sorted(ids),output_sha256=hashlib.sha256(raw.encode()).hexdigest()))
        raise RuntimeError('unknown submission outcome')
    receipt = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=ids.pop(),cli_exit_code=r.returncode,config_sha256=sha(config),manifest_sha256=sha(manifest),head=cfg['head'],kind=cfg['kind'],gpus=0,cpus=8)
    write(control / 'submission.json',receipt)
    print(json.dumps(receipt),flush=True)
    return receipt


if __name__ == '__main__': submit(sys.argv[1])
