"""One-shot formal training submission, gated by validated completed smoke."""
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
    assert cfg['pr'] == 82 and cfg['kind'] == 'train'
    assert cfg['head'] == '0c06930c2717cca10d9494822fbb57f97b1bcb8c'
    assert subprocess.check_output(['git','-C',cfg['repo'],'rev-parse','HEAD'],text=True).strip() == cfg['head']
    assert not subprocess.check_output(['git','-C',cfg['repo'],'status','--porcelain'],text=True).strip()
    for name, digest in cfg['sources'].items():
        assert sha(setup / name) == digest
    stage = Path(cfg['stage_completion'])
    assert sha(stage) == cfg['stage_completion_sha256']
    result = json.loads(stage.read_text())
    assert result['status'] == 'passed' and result['exit_code'] == 0 and result['head'] == cfg['head']
    shared = Path(cfg['shared_root']) / 'completion.json'
    assert sha(shared) == cfg['shared_receipt_sha256']
    ready = json.loads(shared.read_text())
    assert ready['status'] == 'passed' and ready['full_sha256_verified'] is True
    assert ready['manifest_sha256'] == sha(setup / 'all-inputs.json')
    assert ready['files'] == 15765 and ready['bytes'] == 585613985799
    assert cfg['arm'] in ['n-dist','x-dist','x-route','n-selfdistill']
    done = Path(cfg['smoke_completion']); gate = Path(cfg['smoke_gate'])
    assert sha(done) == cfg['smoke_completion_sha256'] and sha(gate) == cfg['smoke_gate_sha256']
    d = json.loads(done.read_text()); g = json.loads(gate.read_text())
    assert d['status'] == 'passed' and d['exit_code'] == 0 and d['head'] == cfg['head']
    assert g['status'] == 'passed' and g['formal_allowed'] is True and g['head'] == cfg['head']
    assert g['train_arms'] == ['x-route','n-selfdistill'] and g['train_steps'] == 4 and g['train_gpus'] == 4
    assert len(g['scores']) == 3 and g['self_distill_nll']['single'] != g['self_distill_nll']['two_pass']
    for score in g['scores']:
        assert sha(score['output']) == score['sha256']
    assert not (Path(cfg['campaign_root']) / cfg['arm'] / '0.6b/s42/cosine').exists(), 'fresh formal arm output required' 


def submit(config):
    config = Path(config); setup = config.parent.parent
    cfg = json.loads(config.read_text())
    gates(cfg, setup)
    manifest = setup / 'manifests' / (config.stem + '.yaml')
    m = json.loads(manifest.read_text())
    roles = m['jobDefVersion']['resource']['arnoldConfig']['roles']
    assert len(roles) == 1 and roles[0]['num'] == 1
    assert roles[0]['gpu'] == cfg['gpus'] == 4 and roles[0]['gpuv'] == 'H100-SXM-80GB'
    assert roles[0]['cpu'] == cfg['cpus'] == 32 and roles[0]['memory'] == 512000
    expected = 'set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 57600s /usr/bin/python3 ' + str(setup / 'worker.py') + ' ' + str(config) + '\n'
    assert cfg['timeout_seconds'] == 57500 and m['jobRunParams']['entrypointFullScript'] == expected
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
    receipt = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=ids.pop(),cli_exit_code=r.returncode,config_sha256=sha(config),manifest_sha256=sha(manifest),head=cfg['head'],kind=cfg['kind'],gpus=4,cpus=32)
    write(control / 'submission.json',receipt)
    print(json.dumps(receipt),flush=True)
    return receipt


if __name__ == '__main__': submit(sys.argv[1])
