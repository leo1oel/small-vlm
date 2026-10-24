"""One explicit CPU staging submission; never automatically retry uncertainty."""
import json
from pathlib import Path
import re
import subprocess
import sys
import hashlib
from shared_cache import now, publish_json, sha
from stage_worker import freeze


def submit(config):
    config = Path(config)
    setup = config.parent.parent
    cfg = json.loads(config.read_text())
    freeze(cfg, setup)
    manifest = setup / 'manifests' / (config.stem + '.yaml')
    m = json.loads(manifest.read_text())
    roles = m['jobDefVersion']['resource']['arnoldConfig']['roles']
    assert len(roles) == 1 and roles[0]['num'] == 1
    assert roles[0]['gpu'] == cfg['gpus'] == 0
    assert roles[0]['cpu'] == cfg['cpus'] == 32 and roles[0]['memory'] == 128000
    assert cfg['timeout_seconds'] == 172800
    expected = 'set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 172800s /usr/bin/python3 ' + str(setup / 'stage_worker.py') + ' ' + str(config) + '\n'
    assert m['jobRunParams']['entrypointFullScript'] == expected
    assert not Path(cfg['shared_root']).exists(), 'Existing partial or complete copy must be reconciled, not replayed'
    assert not (setup / 'STOP').exists() and not (setup.parents[1] / 'STOP').exists()
    control = Path(cfg['control'])
    control.mkdir(parents=True, exist_ok=False)
    publish_json(control / 'submit-invoked.json', dict(at=now(), config_sha256=sha(config), manifest_sha256=sha(manifest)))
    try:
        r = subprocess.run(['/usr/local/bin/mlx', 'job', 'submitv2', '--path', str(manifest)], capture_output=True, text=True, timeout=180)
    except BaseException as exc:
        publish_json(control / 'submission-unknown.json', dict(at=now(), error_class=type(exc).__name__, action='Reconcile receipts and platform before any retry.'))
        raise RuntimeError('submission outcome unknown') from None
    raw = r.stdout + r.stderr
    ids = set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})', raw))
    if len(ids) != 1:
        publish_json(control / 'submission-unknown.json', dict(at=now(), cli_exit_code=r.returncode, candidate_ids=sorted(ids), output_sha256=hashlib.sha256(raw.encode()).hexdigest(), action='Reconcile; do not resubmit.'))
        raise RuntimeError('submission outcome unknown')
    receipt = dict(at=now(), job_id=ids.pop(), cli_exit_code=r.returncode, config_sha256=sha(config), manifest_sha256=sha(manifest), head=cfg['head'], kind=cfg['kind'], gpus=0, cpus=32, shared_root=cfg['shared_root'])
    publish_json(control / 'submission.json', receipt)
    print(json.dumps(receipt), flush=True)
    return receipt


if __name__ == '__main__':
    submit(sys.argv[1])
