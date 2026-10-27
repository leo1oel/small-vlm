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
    from shard_ops import validate
    names,retained=validate(CFG, SETUP)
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
    from shard_ops import merge
    import statistics, shutil
    common = Path('/tmp/small-vlm-eval-inputs') / CFG['input_manifest_sha256']
    local_cp = Path('/tmp/small-vlm-eval-checkpoints') / CFG['checkpoint_manifest_sha256']
    phase = 'local-inputs'
    with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d', timeout=1800):
        run('local-inputs', ['/usr/bin/python3', str(SETUP/'cache_cli.py'),str(common),str(SETUP/'input-manifest.json'),str(WORK/'local-inputs.json')],1800,True)
        run('local-checkpoint', ['/usr/bin/python3',str(SETUP/'cache_cli.py'),str(local_cp),str(SETUP/CFG['checkpoint_manifest']),str(WORK/'local-checkpoint.json')],1200,True)
    os.environ.update(VLM_HF_HOME=str(common/'hf'),HF_HOME=str(common/'hf'),VLM_CHECKPOINTS=str(common/'checkpoints'),VLM_BENCHMARKS=str(common/'benchmarks'),VLM_DATASETS=str(common/'datasets'),VLM_IMAGENET=str(common/'datasets/imagenet'),CAP_LOCAL_CHECKPOINT=str(local_cp),CAP_LOCAL_IMAGES=str(common/'benchmarks/CAPEval/data/image'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',WANDB_MODE='disabled')
    output=Path(CFG['output']);output.mkdir(parents=True,exist_ok=False)
    checklist_lines={json.loads(l)['img_path']:l for l in Path(CFG['checklist']).read_text().splitlines() if l.strip()}
    write(output/'partition.json',dict(original_checklist_sha256=CFG['checklist_sha256'],retained_sha256=CFG['retained_sha256'],retained_count=len(retained),missing_count=sum(map(len,CFG['partitions'])),partitions=CFG['partitions'],anchor=CFG['anchor'],anchor_role='validation only; excluded from missing-work coverage',concurrent_processes=CFG['workers']))
    for i,owned in enumerate(CFG['partitions']):
        d=output/'shards'/str(i);d.mkdir(parents=True)
        (d/'checklist.jsonl').write_text('\n'.join(checklist_lines[k] for k in [CFG['anchor']]+owned)+'\n')
    hardware=json.loads((WORK/'hardware.json').read_text());uuids=['GPU-'+x['uuid'].removeprefix('GPU-') for x in hardware['gpus']]
    telemetry=subprocess.Popen(['/usr/bin/python3',str(SETUP/'telemetry.py'),str(WORK/'gpu-telemetry.jsonl'),str(WORK/'hardware.json'),*uuids],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    phase='caption-shards';child_exit=None
    with (WORK/'phases.jsonl').open('a') as f:f.write(json.dumps(dict(at=now(),phase=phase,event='start',shards=CFG['workers'],missing=sum(map(len,CFG['partitions']))))+'\n')
    for i in range(CFG['workers']):
        env=dict(os.environ,CAP_SHARD_ENTRY=str(SETUP/'caption_child.py'),CAP_CONFIG=str(CONFIG),CAP_SLOT=str(i))
        log=(WORK/('caption-shard-'+str(i)+'.private.log')).open('x')
        p=subprocess.Popen(['bash','-c','source "$REPO/devtools/cluster_env.sh"; exec "$VLM_VENV/bin/python" "$CAP_SHARD_ENTRY" "$CAP_CONFIG" "$CAP_SLOT"'],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        log.close();children.append(p)
    until=min(deadline,time.monotonic()+5400)
    while any(p.poll() is None for p in children):
        stop_check()
        assert all(p.poll() in (None,0) for p in children),'caption shard child failed'
        if time.monotonic()>=until:raise TimeoutError('caption shards fixed-work deadline')
        time.sleep(2)
    assert all(p.returncode==0 for p in children),'caption shard child failed'
    child_exit=0
    with (WORK/'phases.jsonl').open('a') as f:f.write(json.dumps(dict(at=now(),phase=phase,event='exit',exit_code=0))+'\n')
    outputs=[];evidence=[]
    for i,owned in enumerate(CFG['partitions']):
        d=output/'shards'/str(i);r=json.loads((d/'child-public.json').read_text());m=json.loads((d/'captions.metadata.json').read_text())
        assert r['status']=='passed' and r['sdpa_backend']=='math' and r['max_memory_allocated_bytes']<80*(1<<30)
        assert m['checkpoint']==CFG['checkpoint']['path'] and m['decoding']['max_new_tokens']==2048 and m['decoding']['do_sample'] is False and m['decoding']['temperature']==0
        outputs.append(json.loads((d/'captions.json').read_text()));evidence.append(dict(slot=i,owned_images=len(owned),caption_sha256=sha(d/'captions.json'),checklist_sha256=sha(d/'checklist.jsonl'),public=r))
    merged=merge(names,retained,outputs,CFG['partitions'],CFG['anchor'])
    write(output/'capeval-captions.json',merged)
    write(output/'capeval-captions.provenance.json',json.loads(Path(CFG['retained_provenance_path']).read_text()))
    meta=json.loads((output/'shards/0/captions.metadata.json').read_text());counts=[len(v.split()) for v in merged.values()]
    meta.update(num_images=len(merged),checklist_jsonl=CFG['checklist'],images_dir=str(Path(CFG['shared_root'])/'benchmarks/CAPEval/data/image'),physical_images_dir=str(common/'benchmarks/CAPEval/data/image'),caption_words={'mean':statistics.fmean(counts),'min':min(counts),'max':max(counts)},recovery={'retained_count':len(retained),'new_count':len(merged)-len(retained),'source_checkpoint':CFG['checkpoint']['path'],'local_checkpoint_manifest_sha256':CFG['checkpoint_manifest_sha256'],'shards':evidence})
    write(output/'capeval-captions.metadata.json',meta)
    run('caption-stats',[str(PYTHON),str(REPO/'devtools/eval_stats.py'),'caption-stats',str(output/'capeval-captions.json'),'--checkpoint',CFG['checkpoint']['path'],'--max-new-tokens','2048','--output',str(output/'capeval-caption-stats.json')],180)
    stats=json.loads((output/'capeval-caption-stats.json').read_text());assert stats['n_captions']==300 and stats['max_new_tokens']==2048
    validate(CFG,SETUP,fresh=False)
    write(WORK/'captions-gate.json',dict(at=now(),status='passed',step=22667,head=CFG['head'],arm=CFG['arm'],checkpoint=CFG['checkpoint']['path'],caption_count=300,retained_count=len(retained),new_count=300-len(retained),validation_anchors=CFG['workers'],equivalence_passed=True,caption_sha256=sha(output/'capeval-captions.json'),files=[dict(path=str(output/n),bytes=(output/n).stat().st_size,sha256=sha(output/n)) for n in ['capeval-captions.json','capeval-captions.provenance.json','capeval-captions.metadata.json','capeval-caption-stats.json']],judge_inputs_ready=True,all_gpu_evaluations_complete=False,scientific_acceptance=False))
    freeze()
    phase,exit_code='completed',0
except BaseException as error:
    error_class = type(error).__name__
    write(WORK / 'error-public.json', dict(at=now(), phase=phase, error_class=error_class, errno=getattr(error, 'errno', None), frames=[dict(file=Path(f.filename).name, line=f.lineno, function=f.name) for f in traceback.extract_tb(error.__traceback__)]))
finally:
    terminate()
    write(WORK / 'completion.json', dict(at=now(), status='passed' if exit_code == 0 else 'failed', phase=phase, exit_code=exit_code, child_exit_code=child_exit, error_class=error_class, head=CFG['head'], elapsed_seconds=time.monotonic() - started))
raise SystemExit(exit_code)
