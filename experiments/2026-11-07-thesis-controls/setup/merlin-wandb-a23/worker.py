"""Finite zero-GPU W&B closeout, after accepted formal completion."""
import datetime
import json
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import sys
import time
import traceback

from contract import validate
from ranged_copy import sha
from wandb_sync_driver import HEAD

os.umask(0o077)
sys.dont_write_bytecode = True
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
C = Path(sys.argv[1]); S = C.parent.parent; c = json.loads(C.read_text())
R = Path(c['root']); repo = Path(c['repo']); ctrl = Path(c['control'])
W = ctrl/'worker'; W.mkdir()
RT = Path('/tmp/small-vlm-seed-runtime'); PY = RT/'venvs/small-vlm/bin/python'
active = None; phase = 'identity'; child_exit = None; exit_code = 2; started = time.monotonic()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False); handle.write('\n')
        handle.flush(); os.fsync(handle.fileno())


def append(path, value):
    with Path(path).open('a') as handle:
        handle.write(json.dumps(value)+'\n'); handle.flush()


def terminate():
    if active and active.poll() is None:
        os.killpg(active.pid, signal.SIGTERM)
        try:
            active.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(active.pid, signal.SIGKILL); active.wait(10)


def interrupted(sig, frame):
    terminate(); raise SystemExit(128+sig)


def run(label, command, timeout, public=False):
    global active, phase, child_exit
    phase = label; child_exit = None
    append(W/'phases.jsonl', {'at': now(), 'phase': phase, 'event': 'start'})
    with (W/(label+('.log' if public else '.private.log'))).open('xb') as handle:
        active = subprocess.Popen(command, cwd=repo, env=os.environ, stdout=handle,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        try:
            child_exit = active.wait(timeout)
        finally:
            terminate()
    append(W/'phases.jsonl', {'at': now(), 'phase': phase, 'event': 'exit', 'exit_code': child_exit})
    assert child_exit == 0


signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)
try:
    validate(c, S)
    for _ in range(60):
        if (ctrl/'submission.json').exists():
            break
        time.sleep(2)
    submission = json.loads((ctrl/'submission.json').read_text())
    assert submission['config_sha256'] == sha(C)
    job = submission['job_id']
    write(W/'start.json', {'at': now(), 'job_id': job, 'head': HEAD, 'kind': c['kind'],
                          'arm': c['arm'], 'host': socket.gethostname(), 'gpus': 0})
    local = Path('/tmp/small-vlm-wandb-closeout')/job
    local.mkdir(parents=True, exist_ok=False)
    os.environ.update(REPO=str(repo), VLM_CLUSTER='merlin', VLM_RUNNER='seed',
        VLM_SCRATCH=str(R), VLM_RUNTIME_ROOT=str(RT), VLM_VENV=str(PY.parent.parent),
        VLM_RUNTIME_ARCHIVE=str(R/'runtime/smoke1-54d535b-runtime.tar'),
        VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180',
        VLM_SMOKE_DIR=str(W), VLM_WORKER_DIR=str(W), PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=str(repo/'src')+':'+str(repo/'devtools'), CUDA_VISIBLE_DEVICES='',
        WANDB_CACHE_DIR=str(local/'cache'), WANDB_CONFIG_DIR=str(local/'config'),
        WANDB_DATA_DIR=str(local/'data'), WANDB_ARTIFACT_DIR=str(local/'artifacts'),
        TQDM_DISABLE='1')
    os.environ['PATH'] = str(PY.parent)+':'+str(RT/'bin')+':'+os.environ['PATH']
    sys.path.insert(0, str(repo/'devtools'))
    from worker_preflight import DirLock
    from checkpoint_stage import stage
    records = {}
    with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d', timeout=1800):
        run('runtime', ['/usr/bin/python3', str(S/'runtime_stage.py')], 1800, True)
        for item in c['records']:
            phase = 'record-'+item['arm']
            append(W/'phases.jsonl', {'at': now(), 'phase': phase, 'event': 'start'})
            manifest = S/item['manifest']
            records[item['arm']] = stage(manifest, local/item['arm'],
                lambda value: append(W/'record-progress.jsonl', {'at': now(), **value}))
            append(W/'phases.jsonl', {'at': now(), 'phase': phase, 'event': 'exit', 'exit_code': 0})
    write(W/'staged-records.json', records)
    run('wandb-upload', [str(PY), str(S/'sync_entry.py'), str(C)], 18000)
    validate(c, S)
    assert json.loads((W/'upload-validation.json').read_text())['status'] == 'passed'
    phase = 'completed'; exit_code = 0
except BaseException as error:
    write(W/'error-public.json', {'at': now(), 'phase': phase, 'error_class': type(error).__name__,
        'frames': [{'file': Path(frame.filename).name, 'line': frame.lineno, 'function': frame.name}
                   for frame in traceback.extract_tb(error.__traceback__)]})
finally:
    terminate()
    write(W/'completion.json', {'at': now(), 'status': 'passed' if exit_code == 0 else 'failed',
        'exit_code': exit_code, 'phase': phase, 'child_exit_code': child_exit, 'head': HEAD,
        'kind': c['kind'], 'arm': c['arm'], 'elapsed_seconds': time.monotonic()-started})
raise SystemExit(exit_code)
