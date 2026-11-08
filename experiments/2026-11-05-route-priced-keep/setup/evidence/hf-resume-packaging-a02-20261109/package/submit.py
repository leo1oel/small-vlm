"""One-shot CPU packaging submission. Reconcile any unknown response; never retry."""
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
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def validate(path):
    path = Path(path)
    root = path.parent.parent
    config = json.loads(path.read_text())
    assert str(root) == config['package'] and config['kind'] == 'resume-lossless-packaging'
    assert config['hf_writes'] is False and config['source_bytes'] == 417236919014
    assert config['nas_read_streams'] == 4
    for name, expected in config['sources'].items():
        assert '/' not in name and sha(root / name) == expected
    plan = json.loads((root / 'PLAN.json').read_text())
    assert len(plan['files']) == 715 and sum(x['bytes'] for x in plan['files']) == 417236919014
    control = Path(config['control'])
    assert control == root / 'jobs' / path.stem and not control.exists()
    assert not Path(config['output']).exists()
    manifest = root / 'manifests' / (path.stem + '.yaml')
    data = json.loads(manifest.read_text())
    roles = data['jobDefVersion']['resource']['arnoldConfig']['roles']
    assert len(roles) == 1 and (roles[0]['num'], roles[0]['gpu'], roles[0]['cpu'], roles[0]['memory']) == (1, 0, 8, 64000)
    expected = ('set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 86400s /usr/bin/python3 '
                + str(root / 'resume_worker.py') + ' ' + str(path) + ' ' + sha(path) + '\n')
    assert data['jobRunParams']['entrypointFullScript'] == expected
    return config, manifest


def main(path):
    config, manifest = validate(path)
    control = Path(config['control'])
    control.mkdir(parents=True, exist_ok=False)
    write(control / 'submit-invoked.json', dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
          config_sha256=sha(path), manifest_sha256=sha(manifest)))
    try:
        result = subprocess.run(['/usr/local/bin/mlx', 'job', 'submitv2', '--path', str(manifest)],
                                capture_output=True, text=True, timeout=180)
    except BaseException as error:
        write(control / 'submission-unknown.json', dict(error_class=type(error).__name__))
        raise RuntimeError('Reconcile without replay') from None
    raw = result.stdout + result.stderr
    ids = set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})', raw))
    if len(ids) != 1:
        write(control / 'submission-unknown.json', dict(exit_code=result.returncode,
              candidate_ids=sorted(ids), output_sha256=hashlib.sha256(raw.encode()).hexdigest()))
        raise RuntimeError('Reconcile without replay')
    receipt = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), job_id=ids.pop(),
                   cli_exit_code=result.returncode, config_sha256=sha(path), manifest_sha256=sha(manifest),
                   kind=config['kind'], gpus=0, cpus=8, source_bytes=config['source_bytes'], hf_writes=False)
    write(control / 'submission.json', receipt)
    print(json.dumps(receipt))
    return receipt


if __name__ == '__main__':
    main(sys.argv[1])
