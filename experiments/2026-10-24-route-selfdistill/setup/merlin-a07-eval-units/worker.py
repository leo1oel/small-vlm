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
children=[]
telemetry=None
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
    for proc in [active,*children,telemetry]:
        if proc and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait(10)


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


signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)
WORK.mkdir()
exit_code, error_class = 2, None
try:
    freeze()
    from unit_ops import validate
    validate(CFG, SETUP)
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
    run('hardware', [str(PYTHON), str(SETUP / 'hardware.py'), str(CFG['gpus']), str(WORK / 'hardware.json')], 180, True)
    from eval_ops import verify_unit
    from shard_ops import read as read_json
    common=Path('/tmp/small-vlm-eval-inputs')/CFG['input_manifest_sha256']
    benchmarks=Path('/tmp/small-vlm-eval-benchmarks')/CFG['benchmark_manifest_sha256']
    local_cp=Path('/tmp/small-vlm-eval-checkpoint-identity')/CFG['checkpoint_identity_sha256']
    phase='local-inputs'
    with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):
        run('local-inputs',['/usr/bin/python3',str(SETUP/'cache_cli.py'),str(common),str(SETUP/'input-manifest.json'),str(WORK/'local-inputs.json')],1800,True)
        run('local-benchmarks',['/usr/bin/python3',str(SETUP/'cache_cli.py'),str(benchmarks),str(SETUP/'benchmark-manifest.json'),str(WORK/'local-benchmarks.json')],1800,True)
        run('local-checkpoint',['/usr/bin/python3',str(SETUP/'checkpoint_cache.py'),str(local_cp),str(SETUP/CFG['checkpoint_identity']),str(WORK/'local-checkpoint.json')],1200,True)
    cp_receipt=read_json(WORK/'local-checkpoint.json');weight_hashes={x['relative']:x['sha256'] for x in cp_receipt['files'] if x['relative'].endswith('.safetensors')}
    CFG['checkpoint_weight_hashes']={str(CFG['step']):weight_hashes}
    os.environ.update(VLM_HF_HOME=str(common/'hf'),HF_HOME=str(common/'hf'),VLM_CHECKPOINTS=str(common/'checkpoints'),VLM_BENCHMARKS=str(benchmarks/'benchmarks'),VLM_COCO1000=str(benchmarks/'benchmarks/paper-heldout-20261002-coco-val1000'),RECAP256=str(benchmarks/'benchmarks/evalset-recap256'),VLM_DATASETS=str(benchmarks/'datasets'),VLM_IMAGENET=str(benchmarks/'datasets/imagenet'),UNIT_LOCAL_CHECKPOINT=str(local_cp),OMP_NUM_THREADS='2' if CFG['part']=='milestone' else '8',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',WANDB_MODE='disabled',VLM_ARM=CFG['arm']+'-s42')
    for n in ['LIMIT','SELF_DISTILL_PATH','CAPARENA_JUDGE_MODEL']:os.environ.pop(n,None)
    output=Path(CFG['output']);output.mkdir(parents=True,exist_ok=False)
    hashes=[]
    for n in sorted(CFG['checkpoint']['files']):
        if n.endswith('.safetensors') or n.endswith('config.json'):hashes.append(sha(local_cp/n)+'  '+str(Path(CFG['checkpoint']['path'])/n))
    (output/'checkpoint-sha256.txt').write_text('\n'.join(hashes)+'\n')
    run('provenance',['bash','-c','source "$REPO/devtools/cluster_env.sh"; source "$REPO/devtools/launcher_provenance.sh"; write_provenance "$UNIT_OUTPUT"'],180,extra_env={'UNIT_OUTPUT':str(output)})
    write(output/'local-file-mapping.json',dict(head=CFG['head'],checkpoint=CFG['checkpoint']['path'],local_checkpoint=str(local_cp),checkpoint_identity_sha256=CFG['checkpoint_identity_sha256'],weight_files_sha256=weight_hashes,benchmark_manifest_sha256=CFG['benchmark_manifest_sha256'],components=CFG['components'],scope='Only file IO paths and independent component scheduling change; original score module settings remain.'))
    hardware=read_json(WORK/'hardware.json');uuids=['GPU-'+x['uuid'].removeprefix('GPU-') for x in hardware['gpus']]
    telemetry=subprocess.Popen(['/usr/bin/python3',str(SETUP/'telemetry.py'),str(WORK/'gpu-telemetry.jsonl'),str(WORK/'hardware.json'),*uuids],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    phase=str(CFG['step'])+'-'+CFG['part'];child_exit=None
    with (WORK/'phases.jsonl').open('a') as f:f.write(json.dumps(dict(at=now(),phase=phase,event='start',components=CFG['components']))+'\n')
    for component in CFG['components']:
        env=dict(os.environ,UNIT_ENTRY=str(SETUP/'unit_child.py'),UNIT_CONFIG=str(CONFIG),UNIT_COMPONENT=component)
        log=(WORK/(component+'.private.log')).open('x')
        p=subprocess.Popen(['bash','-c','source "$REPO/devtools/cluster_env.sh"; exec "$VLM_VENV/bin/python" "$UNIT_ENTRY" "$UNIT_CONFIG" "$UNIT_COMPONENT"'],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close();children.append(p)
    while any(p.poll() is None for p in children):
        stop_check();assert all(p.poll() in (None,0) for p in children),'component failed';time.sleep(2)
    assert all(p.returncode==0 for p in children),'component failed';child_exit=0
    with (WORK/'phases.jsonl').open('a') as f:f.write(json.dumps(dict(at=now(),phase=phase,event='exit',exit_code=0))+'\n')
    for component in CFG['components']:
        r=read_json(WORK/(component+'-public.json'));assert r['status']=='passed' and r['checkpoint']==CFG['checkpoint']['path'] and r['max_memory_allocated_bytes']<80*(1<<30)
    units=[]
    if CFG['part']=='milestone':units.append(dict(step=CFG['step'],part='milestone',output=str(output)))
    if CFG['include_two_pass']:units.append(dict(step=CFG['step'],part='coco-two-pass',output=CFG['two_pass_output']))
    verified=[]
    for u in units:
        r=verify_unit(CFG,u);write(WORK/(str(u['step'])+'-'+u['part']+'-verification.json'),r);verified.append(r)
    from checkpoint_cache import verify as verify_local_cp
    verify_local_cp(local_cp,SETUP/CFG['checkpoint_identity'])
    validate(CFG,SETUP,fresh=False)
    write(WORK/'unit-gate.json',dict(at=now(),status='passed',head=CFG['head'],arm=CFG['arm'],step=CFG['step'],units=verified,scientific_acceptance=False,all_evaluations_complete=False))
    freeze()
    phase,exit_code='completed',0
except BaseException as error:
    error_class = type(error).__name__
    write(WORK / 'error-public.json', dict(at=now(), phase=phase, error_class=error_class, errno=getattr(error, 'errno', None), frames=[dict(file=Path(f.filename).name, line=f.lineno, function=f.name) for f in traceback.extract_tb(error.__traceback__)]))
finally:
    terminate()
    write(WORK / 'completion.json', dict(at=now(), status='passed' if exit_code == 0 else 'failed', phase=phase, exit_code=exit_code, child_exit_code=child_exit, error_class=error_class, head=CFG['head'], elapsed_seconds=time.monotonic() - started))
raise SystemExit(exit_code)
