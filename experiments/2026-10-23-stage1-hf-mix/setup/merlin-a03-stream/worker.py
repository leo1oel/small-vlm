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
    seconds = 600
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
    assert CFG['pr'] == 80 and CFG['kind'] == 'stream-benchmark' and CFG['gpus'] == 0 and CFG['cpus'] == 8
    prep = Path(CFG['preparation_completion'])
    assert sha(prep) == CFG['preparation_completion_sha256']
    assert json.loads(prep.read_text())['status'] == 'passed'
    with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d', timeout=1800):
        data = cache('exclusion-inputs.json')
    info = json.loads((data / 'datasets/stage1-exclusion-dhash-hv-v2/manifest.json').read_text())
    assert info['count'] == 7004909 and info['sha256'] == CFG['exclusion_sha256']
    assert all(v['failed'] == 0 for v in info['inputs'].values())
    local = Path('/tmp/small-vlm-benchmark') / job
    local.mkdir(parents=True, exist_ok=False)
    mount = json.loads(subprocess.check_output(['findmnt','-J','-T',str(local),'-o','TARGET,SOURCE,FSTYPE'],text=True))['filesystems'][0]
    assert mount['fstype'] in ['overlay','ext4','xfs','btrfs'], 'benchmark caches must be on local disk'
    import shutil
    assert shutil.disk_usage(local).free > 40 << 30
    os.environ.update(VLM_HF_HOME=str(local/'hf'),VLM_DATASETS=str(data/'datasets'),VLM_RUNS_ROOT=str(local/'runs'),WANDB_MODE='disabled',SOURCE_DURATION='120',DURATION='900')
    overrides = CFG['hub_overrides']
    os.environ['BENCH_ARGS'] = '--rank 0 --world-size 4 --batch-size 128 --need 157 ' + ' '.join('--override ' + x for x in overrides)
    write(WORK/'benchmark-inputs.json',dict(at=now(),status='passed',local_root=str(local),filesystem=mount,free_bytes=shutil.disk_usage(local).free,exclusion_sha256=info['sha256'],count=info['count'],undecodable_failures=0,hub_overrides=overrides))
    args = [str(PYTHON), str(SETUP/'hf_job_env.py'), '--repo', str(REPO), '--loader-sha256', CFG['auth_loader_sha256'], '--receipt', str(WORK/'hf-auth.json'), '--', 'bash', str(REPO/'devtools/benchmark_stage1_stream.slurm'), 'sources', 'mix']
    try:
        run('stream-benchmark', args, 3300)
    finally:
        results = local/'runs/stage1-stream'/job
        for name in ['sources-results.json','mix-results.json']:
            path = results/name
            if path.exists():
                payload = json.loads(path.read_text())
                # Public measurements contain numerical metrics/source names only.
                allowed = ['host','cpus','rank','world_size','batch_size','need_rows_per_s','imagenet','cc12m','places365','docmatix','websight','rows_per_s','times_need','first_batch_s','net_rx_mb_per_s','stats','resume_first_batch_s','resumed_source_rows','saved_source_rows','state_bytes','topology','verdict']
                clean = {k:v for k,v in payload.items() if k in allowed}
                finite(clean)
                write(WORK/name,clean)
                write(WORK/(name+'.identity.json'),dict(sha256=sha(path),bytes=path.stat().st_size,source=str(path)))
    sources = json.loads((WORK/'sources-results.json').read_text())
    mix = json.loads((WORK/'mix-results.json').read_text())
    for result in [sources,mix]:
        assert result['rank']==0 and result['world_size']==4 and result['batch_size']==128 and result['need_rows_per_s']==157
    assert all(sources[n]['stats']['images']>0 for n in ['imagenet','cc12m','places365','docmatix','websight'])
    allowed = mix['verdict'] in ['gpu-bound','gpu-bound with margin'] and mix['rows_per_s']>=157
    write(WORK/'benchmark-gate.json',dict(at=now(),technical_completion=True,smoke_allowed=allowed,verdict=mix['verdict'],images_per_second_per_rank=mix['rows_per_s'],need=157,source_failures={n:sources[n]['stats']['failed'] for n in ['imagenet','cc12m','places365','docmatix','websight']},head=CFG['head']))
    freeze()
    phase, exit_code = 'completed', 0
except BaseException as error:
    error_class = type(error).__name__
    write(WORK / 'error-public.json', dict(at=now(), phase=phase, error_class=error_class, errno=getattr(error, 'errno', None), frames=[dict(file=Path(f.filename).name, line=f.lineno, function=f.name) for f in traceback.extract_tb(error.__traceback__)]))
finally:
    terminate()
    write(WORK / 'completion.json', dict(at=now(), status='passed' if exit_code == 0 else 'failed', phase=phase, exit_code=exit_code, child_exit_code=child_exit, error_class=error_class, head=CFG['head'], elapsed_seconds=time.monotonic() - started))
raise SystemExit(exit_code)
