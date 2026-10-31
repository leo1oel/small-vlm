"""One-shot Stage-1 formal submission, gated by passed Stage-1 smoke."""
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
    assert cfg['pr'] == 80 and cfg['kind'] == 'stage1-train'
    assert cfg['head'] == 'ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce'
    assert subprocess.check_output(['git','-C',cfg['repo'],'rev-parse','HEAD'],text=True).strip() == cfg['head']
    assert not subprocess.check_output(['git','-C',cfg['repo'],'status','--porcelain'],text=True).strip()
    assert sha(Path(cfg['repo'])/'uv.lock') == '47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
    for name, digest in cfg['sources'].items():
        assert sha(setup / name) == digest
    done=Path(cfg['benchmark_completion']); gate=Path(cfg['benchmark_gate'])
    assert sha(done)==cfg['benchmark_completion_sha256'] and sha(gate)==cfg['benchmark_gate_sha256']
    d=json.loads(done.read_text());g=json.loads(gate.read_text())
    assert d['status']=='passed' and d['exit_code']==0 and d['head']==cfg['head']
    assert g['smoke_allowed'] is True and g['head']==cfg['head'] and g['images_per_second_per_rank']>=157 and g['verdict'] in ['gpu-bound','gpu-bound with margin']
    assert all(v==0 for v in g['source_failures'].values())
    done=Path(cfg['smoke_completion']); gate=Path(cfg['smoke_gate'])
    assert sha(done)==cfg['smoke_completion_sha256'] and sha(gate)==cfg['smoke_gate_sha256']
    d=json.loads(done.read_text());g=json.loads(gate.read_text())
    assert d['status']=='passed' and d['exit_code']==0 and d['head']==cfg['head']
    assert g['formal_allowed'] is True and g['status']=='passed' and g['head']==cfg['head']
    verification=gate.parent/'stage1-verification.json'
    assert sha(verification)==g['verification_sha256']
    v=json.loads(verification.read_text());assert v['status']=='passed' and v['step']==4 and v['world_size']==1 and v['head']==cfg['head']
    assert v['training_contract']['max_steps']==12520 and v['training_contract']['seed']==42
    assert v['dataset_mixture']['exclusion']['sha256']==cfg['exclusion_sha256']
    assert not (Path(cfg['campaign_root'])/'s1-arm-e-mix/0.6b/s42/cosine').exists(), 'fresh formal Stage-1 output required'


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
