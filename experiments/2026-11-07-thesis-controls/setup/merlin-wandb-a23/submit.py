"""One-shot CPU-only submission; caller must first pass the preparation budget."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from contract import SETUP, STEM, validate as validate_identity
from ranged_copy import sha


def write(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2); handle.write('\n'); handle.flush()


def validate(path):
    path = Path(path); setup = path.parent.parent; config = json.loads(path.read_text())
    assert setup == SETUP and path.stem == STEM
    validate_identity(config, setup)
    control = Path(config['control'])
    assert control == setup/'jobs'/STEM and not control.exists()
    manifest = setup/'manifests'/(STEM+'.yaml')
    value = json.loads(manifest.read_text())
    roles = value['jobDefVersion']['resource']['arnoldConfig']['roles']
    assert len(roles) == 1 and (roles[0]['num'], roles[0]['gpu'], roles[0]['cpu'], roles[0]['memory']) == (1, 0, 4, 64000)
    expected = ('set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s '
                '21600s /usr/bin/python3 '+str(setup/'worker.py')+' '+str(path)+'\n')
    assert value['jobRunParams']['entrypointFullScript'] == expected
    return config, manifest


def submit(path):
    config, manifest = validate(path)
    control = Path(config['control']); control.mkdir(parents=True, exist_ok=False)
    write(control/'submit-invoked.json', {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'config_sha256': sha(path), 'manifest_sha256': sha(manifest)})
    try:
        result = subprocess.run(['/usr/local/bin/mlx', 'job', 'submitv2', '--path', str(manifest)],
                                capture_output=True, text=True, timeout=180)
    except BaseException as error:
        write(control/'submission-unknown.json', {'error_class': type(error).__name__})
        raise RuntimeError('reconcile; do not replay') from None
    raw = result.stdout+result.stderr
    ids = set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})', raw))
    if len(ids) != 1:
        write(control/'submission-unknown.json', {'exit_code': result.returncode,
            'candidate_ids': sorted(ids), 'output_sha256': hashlib.sha256(raw.encode()).hexdigest()})
        raise RuntimeError('reconcile; do not replay')
    receipt = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'job_id': ids.pop(), 'cli_exit_code': result.returncode, 'config_sha256': sha(path),
        'manifest_sha256': sha(manifest), 'head': config['head'], 'arm': config['arm'],
        'kind': config['kind'], 'gpus': 0, 'cpus': 4}
    write(control/'submission.json', receipt)
    print(json.dumps(receipt), flush=True)
    return receipt


if __name__ == '__main__':
    submit(sys.argv[1])
