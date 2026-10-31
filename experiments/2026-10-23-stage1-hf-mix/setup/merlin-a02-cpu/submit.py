"""Submit one explicit fresh config exactly once; an uncertain outcome is a hold."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')


def submit(config_path):
    config_path = Path(config_path)
    setup = config_path.parent.parent
    cfg = json.loads(config_path.read_text())
    control = Path(cfg['control'])
    manifest = setup / 'manifests' / (config_path.stem + '.yaml')
    assert cfg['pr'] == 80 and cfg['gpus'] == 0 and cfg['kind'] == 'prepare-exclusion'
    previous = Path(cfg['predecessor_completion'])
    assert sha(previous) == cfg['predecessor_completion_sha256']
    failure = json.loads(previous.read_text())
    assert failure['status'] == 'failed' and failure['phase'] == 'cache-recap-inputs' and failure['error_class'] == 'TimeoutError'
    assert failure['head'] == cfg['head']
    assert cfg['kind'] in ['smoke', 'prepare-exclusion', 'train']
    assert subprocess.check_output(['git', '-C', cfg['repo'], 'rev-parse', 'HEAD'], text=True).strip() == cfg['head']
    assert not subprocess.check_output(['git', '-C', cfg['repo'], 'status', '--porcelain'], text=True).strip()
    for name, digest in cfg['sources'].items():
        assert sha(setup / name) == digest
    if cfg['kind'] == 'train':
        gate = Path(cfg['smoke_gate'])
        assert sha(gate) == cfg['smoke_gate_sha256']
        assert json.loads(gate.read_text())['formal_allowed'] is True
    assert not (setup / 'STOP').exists()
    assert not (setup.parents[1] / 'STOP').exists()
    control.mkdir(parents=True, exist_ok=False)
    write(control / 'submit-invoked.json', dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), config_sha256=sha(config_path), manifest_sha256=sha(manifest)))
    try:
        result = subprocess.run(['/usr/local/bin/mlx', 'job', 'submitv2', '--path', str(manifest)], capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        write(control / 'submission-unknown.json', dict(error_class='TimeoutExpired', action='Reconcile the native platform and receipts; never resubmit blindly.'))
        raise
    raw = result.stdout + result.stderr
    ids = set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})', raw))
    if len(ids) != 1:
        write(control / 'submission-unknown.json', dict(cli_exit_code=result.returncode, output_sha256=hashlib.sha256(raw.encode()).hexdigest(), candidate_ids=sorted(ids), action='Reconcile native platform; never resubmit blindly.'))
        raise RuntimeError('submission outcome uncertain')
    receipt = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), job_id=ids.pop(), cli_exit_code=result.returncode, config_sha256=sha(config_path), manifest_sha256=sha(manifest), head=cfg['head'], kind=cfg['kind'], gpus=cfg['gpus'], cpus=cfg['cpus'])
    write(control / 'submission.json', receipt)
    print(json.dumps(receipt), flush=True)
    return receipt


if __name__ == '__main__':
    submit(sys.argv[1])
