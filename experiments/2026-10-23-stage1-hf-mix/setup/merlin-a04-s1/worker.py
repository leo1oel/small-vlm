"""One-shot Merlin adapter; scientific code stays at the approved commit.

Private subprocess logs are retained but never read by this adapter. Public receipts
contain phase, exits, fixed input identities and verified scientific outputs only.
"""
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

os.umask(0o077)
sys.dont_write_bytecode = True
CONFIG = Path(sys.argv[1])
CFG = json.loads(CONFIG.read_text())
SETUP = CONFIG.parent.parent
REPO = Path(CFG['repo'])
ROOT = Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed')
CONTROL = Path(CFG['control'])
WORK = CONTROL / 'worker'
RUNTIME = Path('/tmp/small-vlm-seed-runtime')
PYTHON = RUNTIME / 'venvs/small-vlm/bin/python'
phase, child_exit, active = 'identity', None, None
started = time.monotonic()
deadline = started + CFG['timeout_seconds'] - 120


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def freeze():
    assert subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip() == CFG['head']
    assert not subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain'], text=True).strip()
    assert sha(REPO / 'uv.lock') == '47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
    for name, digest in CFG['sources'].items():
        assert sha(SETUP / name) == digest, 'launch source changed'


def stop_check():
    if any(p.exists() for p in [ROOT / 'setup/STOP', SETUP / 'STOP', CONTROL / 'STOP']):
        raise RuntimeError('operator STOP')
    if time.monotonic() >= deadline:
        raise TimeoutError('worker deadline')


def terminate():
    if active and active.poll() is None:
        os.killpg(active.pid, signal.SIGTERM)
        try:
            active.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(active.pid, signal.SIGKILL)
            active.wait(10)


def interrupted(sig, _frame):
    terminate()
    raise SystemExit(128 + sig)


def run(label, command, timeout, public=False, extra_env=None):
    global phase, child_exit, active
    stop_check()
    phase, child_exit = label, None
    with (WORK / 'phases.jsonl').open('a') as f:
        f.write(json.dumps(dict(at=now(), phase=phase, event='start')) + '\n')
    env = dict(os.environ, **(extra_env or {}))
    log = WORK / (label + ('.log' if public else '.private.log'))
    with log.open('x') as f:
        active = subprocess.Popen(command, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        until = min(deadline, time.monotonic() + timeout)
        try:
            while active.poll() is None:
                stop_check()
                if time.monotonic() >= until:
                    raise TimeoutError(label)
                time.sleep(2)
            child_exit = active.returncode
        finally:
            terminate()
    with (WORK / 'phases.jsonl').open('a') as f:
        f.write(json.dumps(dict(at=now(), phase=phase, event='exit', exit_code=child_exit)) + '\n')
    if child_exit != 0:
        raise RuntimeError('subprocess failed')


def finite(value):
    if isinstance(value, float):
        assert math.isfinite(value), 'nonfinite scientific output'
    elif isinstance(value, dict):
        for x in value.values():
            finite(x)
    elif isinstance(value, list):
        for x in value:
            finite(x)


def cache(name):
    manifest = SETUP / name
    dest = Path('/tmp/small-vlm-inputs') / sha(manifest)
    seconds = 1800 if name == 'model-inputs.json' else 600
    run('cache-' + name[:-5], [str(PYTHON), str(SETUP / 'cache_stage.py'), str(manifest), str(dest), str(WORK / (name[:-5] + '-cache.json'))], seconds, True)
    return dest


signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)
WORK.mkdir()
exit_code, error_class = 2, None
try:
    freeze()
    for _ in range(60):
        if (CONTROL / 'submission.json').exists():
            break
        time.sleep(2)
    submission = json.loads((CONTROL / 'submission.json').read_text())
    assert submission['config_sha256'] == sha(CONFIG)
    job = submission['job_id']
    write(WORK / 'start.json', dict(at=now(), job_id=job, host=socket.gethostname(), head=CFG['head'], kind=CFG['kind'], config_sha256=sha(CONFIG)))
    for key in ['SLURM_JOB_NUM_NODES', 'SLURM_NNODES', 'SLURM_GPUS_ON_NODE', 'SLURM_GPUS_PER_NODE', 'WORLD_SIZE', 'RANK', 'LOCAL_RANK']:
        os.environ.pop(key, None)
    cuda = RUNTIME / 'cuda13/usr/local/cuda-13.0'
    os.environ.update(REPO=str(REPO), VLM_CLUSTER='merlin', VLM_RUNNER='seed', VLM_EXPERIMENT=CFG['experiment'], VLM_SCRATCH=str(ROOT), VLM_RUNS_ROOT=str(ROOT / 'runs'), VLM_RUNTIME_ROOT=str(RUNTIME), VLM_RUNTIME_ARCHIVE=str(ROOT / 'runtime/smoke1-54d535b-runtime.tar'), VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180', VLM_VENV=str(PYTHON.parent.parent), VLM_SMOKE_DIR=str(WORK), VLM_WORKER_DIR=str(WORK), VLM_JOB_ID=job, SLURM_JOB_ID=job, SLURM_CPUS_PER_TASK=str(CFG['cpus']), PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', PYTHONPATH=str(REPO / 'src') + ':' + str(REPO / 'devtools'), VLM_CUDA_HOME=str(cuda), VLM_CUDA_COMPAT_DIR=str(cuda / 'compat'), CUDA_HOME=str(cuda), CUDA_PATH=str(cuda), VLM_LOCAL_CACHE='/tmp', MSC_CACHE_DIR='/tmp/small-vlm-jobs/job-' + job + '/msc-cache', VLM_OP=str(ROOT / 'runtime/op-2.41.0'), VLM_OP_TOKEN_FILE=str(ROOT / 'private/runners-token'), VLM_WANDB_MODE='offline', WANDB_MODE='disabled' if CFG['kind'] == 'smoke' else 'offline', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', AUTO_REQUEUE='0', RETURN_CHECKPOINTS='0')
    os.environ['PATH'] = str(PYTHON.parent) + ':' + str(RUNTIME / 'bin') + ':' + str(cuda / 'bin') + ':' + os.environ['PATH']
    os.environ['LD_LIBRARY_PATH'] = str(cuda / 'compat') + (':' + os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
    sys.path.insert(0, str(REPO / 'devtools'))
    from worker_preflight import DirLock
    with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d', timeout=1800):
        run('runtime', ['/usr/bin/python3', str(SETUP / 'runtime_stage.py')], 1800, True)
    os.environ['PREFLIGHT_OUT'] = str(WORK / 'worker-preflight.json')
    run('worker-preflight', ['bash', str(REPO / 'devtools/worker_preflight.slurm')], 180, True)
    assert CFG['pr'] == 80 and CFG['kind'] in ['stage1-smoke','stage1-train']
    smoke = CFG['kind'] == 'stage1-smoke'
    assert CFG['gpus'] == (1 if smoke else 4) and CFG['cpus'] == 8 * CFG['gpus']
    benchmark = Path(CFG['benchmark_completion']); gate = Path(CFG['benchmark_gate'])
    assert sha(benchmark) == CFG['benchmark_completion_sha256'] and sha(gate) == CFG['benchmark_gate_sha256']
    assert json.loads(benchmark.read_text())['status'] == 'passed'
    measured = json.loads(gate.read_text())
    assert measured['smoke_allowed'] is True and measured['head'] == CFG['head'] and measured['images_per_second_per_rank'] >= 157
    if not smoke:
        done = Path(CFG['smoke_completion']); smoke_gate = Path(CFG['smoke_gate'])
        assert sha(done) == CFG['smoke_completion_sha256'] and sha(smoke_gate) == CFG['smoke_gate_sha256']
        assert json.loads(done.read_text())['status'] == 'passed'
        accepted = json.loads(smoke_gate.read_text()); assert accepted['formal_allowed'] is True and accepted['head'] == CFG['head']
    run('hardware', [str(PYTHON), str(SETUP/'hardware.py'), str(CFG['gpus']), str(WORK/'hardware.json')], 180, True)
    with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d', timeout=1800):
        models = cache('model-inputs.json')
        data = cache('exclusion-inputs.json')
    local = Path('/tmp/small-vlm-stage1')/job
    local.mkdir(parents=True,exist_ok=False)
    os.environ.update(VLM_HF_HOME=str(models/'hf'),VLM_DATASETS=str(data/'datasets'),HF_DATASETS_CACHE=str(local/'datasets-cache'),WANDB_MODE='disabled' if smoke else 'offline',TRITON_CACHE_DIR=str(local/'triton'),TORCHINDUCTOR_CACHE_DIR=str(local/'inductor'))
    out = Path(CFG['campaign_root'])/'s1-arm-e-mix/0.6b/s42'/('cosine-smoke' if smoke else 'cosine')
    assert not out.exists(), 'fresh Stage-1 output required'
    args = [str(PYTHON),str(SETUP/'hf_job_env.py'),'--repo',str(REPO),'--loader-sha256',CFG['auth_loader_sha256'],'--receipt',str(WORK/'hf-auth.json'),'--','bash',str(REPO/'devtools/train_campaign.slurm'),'s1-arm-e-mix','--size','0.6b','--seed','42','--mode','smoke' if smoke else 'full','--root',CFG['campaign_root'],'--',*CFG['hub_overrides']]
    run('train-s1-arm-e-mix',args,7200 if smoke else 43200)
    from verify_stage1 import validate
    result = validate(out, CFG['gpus'], 4 if smoke else 12520, CFG['exclusion_sha256'])
    write(WORK/'stage1-verification.json',dict(at=now(),head=CFG['head'],**result))
    if smoke:write(WORK/'smoke-gate.json',dict(at=now(),status='passed',formal_allowed=True,head=CFG['head'],checkpoint=result['checkpoint'],verification_sha256=sha(WORK/'stage1-verification.json')))
    freeze()
    phase, exit_code = 'completed', 0
except BaseException as error:
    error_class = type(error).__name__
    write(WORK / 'error-public.json', dict(at=now(), phase=phase, error_class=error_class, errno=getattr(error, 'errno', None), frames=[dict(file=Path(f.filename).name, line=f.lineno, function=f.name) for f in traceback.extract_tb(error.__traceback__)]))
finally:
    terminate()
    write(WORK / 'completion.json', dict(at=now(), status='passed' if exit_code == 0 else 'failed', phase=phase, exit_code=exit_code, child_exit_code=child_exit, error_class=error_class, head=CFG['head'], elapsed_seconds=time.monotonic() - started))
raise SystemExit(exit_code)
