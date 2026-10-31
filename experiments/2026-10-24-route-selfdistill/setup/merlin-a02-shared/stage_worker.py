"""One-shot CPU shared-input preparation. No credential reads or GPU work."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import shutil
from shared_cache import now, prepare, publish_json, sha

os.umask(0o077)
sys.dont_write_bytecode = True


def freeze(cfg, setup):
    assert cfg['kind'] == 'prepare-shared' and cfg['gpus'] == 0 and cfg['cpus'] == 32
    assert subprocess.check_output(['git', '-C', cfg['repo'], 'rev-parse', 'HEAD'], text=True).strip() == cfg['head']
    assert not subprocess.check_output(['git', '-C', cfg['repo'], 'status', '--porcelain'], text=True).strip()
    assert sha(Path(cfg['repo']) / 'uv.lock') == '47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
    for name, digest in cfg['sources'].items():
        assert sha(setup / name) == digest
    prior = Path(cfg['predecessor_completion'])
    assert sha(prior) == cfg['predecessor_sha256']
    old = json.loads(prior.read_text())
    assert old['status'] == 'failed' and old['phase'] == 'cache-recap-inputs'
    assert old['error_class'] == 'TimeoutError' and old['head'] == cfg['head']


def main(config):
    config = Path(config)
    cfg = json.loads(config.read_text())
    setup, control = config.parent.parent, Path(cfg['control'])
    work = control / 'worker'
    work.mkdir()
    started = time.monotonic()
    phase, error, exit_code = 'identity', None, 2
    def interrupted(sig, _):
        raise SystemExit(128 + sig)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        freeze(cfg, setup)
        for _ in range(60):
            if (control / 'submission.json').exists():
                break
            time.sleep(2)
        submitted = json.loads((control / 'submission.json').read_text())
        assert submitted['config_sha256'] == sha(config)
        publish_json(work / 'start.json', dict(at=now(), host=socket.gethostname(), head=cfg['head'],
                     job_id=submitted['job_id'], kind=cfg['kind'], config_sha256=sha(config), gpus=0))
        phase = 'copy-verify-shared-inputs'
        def progress(row):
            row.update(at=now(), free_bytes=shutil.disk_usage(Path(cfg['shared_root']).parent).free)
            with (work / 'progress.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
        with (work / 'phases.jsonl').open('a') as f:
            f.write(json.dumps(dict(at=now(), phase=phase, event='start')) + '\n')
        result = prepare(setup / 'all-inputs.json', cfg['shared_root'], cfg['shared_mount'], progress)
        freeze(cfg, setup)
        publish_json(work / 'shared-validation.json', result)
        exit_code = 0
    except BaseException as exc:
        error = type(exc).__name__
    finally:
        publish_json(work / 'completion.json', dict(at=now(), status='passed' if exit_code == 0 else 'failed',
                     phase=phase, exit_code=exit_code, error_class=error, head=cfg['head'],
                     elapsed_s=round(time.monotonic() - started, 3), shared_root=cfg['shared_root']))
    return exit_code


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
