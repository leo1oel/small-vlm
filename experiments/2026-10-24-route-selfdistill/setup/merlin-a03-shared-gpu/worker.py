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


def verify_training(out, arm, smoke):
    step = 4 if smoke else 22667
    cp = out / f'checkpoint-{step}'
    state = json.loads((cp / 'trainer_state.json').read_text())
    complete = json.loads((cp / 'checkpoint_complete.json').read_text())
    assert state['global_step'] == complete['global_step'] == step
    assert complete['world_size'] == 4
    rows = [r for r in state['log_history'] if 'loss' in r]
    finite(rows)
    assert rows and rows[-1]['step'] == step
    if smoke:
        assert [r['step'] for r in rows] == [1, 2, 3, 4]
        assert all(r['peak_memory_allocated_gib'] < 80 for r in rows)
        for r in rows:
            assert 'grad_norm' in r
            if arm == 'x-route':
                assert all(abs(r[f'route_keep_l{i:02}'] - 1) < 1e-6 for i in range(1, 29))
                assert abs(r['route_gate'] - 0.95257413) < 1e-4
                assert r['route_penalty_weight'] == 0
            elif arm == 'n-selfdistill':
                assert all(r[k] > 0 for k in ['caption_single_ce', 'caption_two_pass_ce', 'caption_self_distill_kl'])
    write(WORK / f'{arm}-training-verification.json', dict(at=now(), status='passed', checkpoint=str(cp), global_step=step, world_size=4, rows=rows if smoke else [rows[-1]], trainer_state_sha256=sha(cp / 'trainer_state.json')))
    return cp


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
    with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d', timeout=10800):
        run('runtime', ['/usr/bin/python3', str(SETUP / 'runtime_stage.py')], 1800, True)
    os.environ['PREFLIGHT_OUT'] = str(WORK / 'worker-preflight.json')
    run('worker-preflight', ['bash', str(REPO / 'devtools/worker_preflight.slurm')], 180, True)
    run('hardware', [str(PYTHON), str(SETUP / 'hardware.py'), str(CFG['gpus']), str(WORK / 'hardware.json')], 180, True)
    # The owner-approved CPU job published this immutable shared cache.
    # GPU workers perform metadata verification only; no corpus copying.
    from shared_cache import verify as verify_shared
    stage_completion = Path(CFG['stage_completion'])
    assert sha(stage_completion) == CFG['stage_completion_sha256']
    stage_result = json.loads(stage_completion.read_text())
    assert stage_result['status'] == 'passed' and stage_result['head'] == CFG['head']
    shared = Path(CFG['shared_root'])
    verified = verify_shared(SETUP / 'all-inputs.json', shared, CFG['shared_receipt_sha256'], CFG['shared_mount'])
    write(WORK / 'shared-input-verification.json', verified)
    os.environ.update(VLM_HF_HOME=str(shared / 'hf'), VLM_CHECKPOINTS=str(shared / 'checkpoints'), VLM_BENCHMARKS=str(shared / 'benchmarks'), VLM_COCO1000=str(shared / 'benchmarks/paper-heldout-20261002-coco-val1000'), VLM_DATASETS=str(shared / 'datasets'), VLM_RECAP_WDS=str(shared / 'datasets/encoder-recap-clean-v1'), VLM_IMAGENET=str(shared / 'datasets/imagenet'))
    assert CFG['pr'] == 82 and CFG['gpus'] == 4
    smoke = CFG['kind'] == 'smoke'
    assert CFG['kind'] in ['smoke', 'train']
    if not smoke:
        gate = Path(CFG['smoke_gate'])
        assert sha(gate) == CFG['smoke_gate_sha256']
        gate_data = json.loads(gate.read_text())
        assert gate_data['formal_allowed'] is True and gate_data['head'] == CFG['head']
        smoke_completion = Path(CFG['smoke_completion'])
        assert sha(smoke_completion) == CFG['smoke_completion_sha256']
        assert json.loads(smoke_completion.read_text())['status'] == 'passed'
    arms = ['x-route', 'n-selfdistill'] if smoke else [CFG['arm']]
    assert all(a in ['n-dist', 'x-dist', 'x-route', 'n-selfdistill'] for a in arms)
    checkpoints = {}
    for arm in arms:
        out = Path(CFG['campaign_root']) / arm / '0.6b/s42' / ('cosine-smoke' if smoke else 'cosine')
        assert not out.exists(), 'fresh output required; never replay smoke or consumed training'
        args = [arm, '--size', '0.6b', '--seed', '42', '--mode', 'smoke' if smoke else 'full', '--root', CFG['campaign_root']]
        run('train-' + arm, ['bash', str(REPO / 'devtools/train_campaign.slurm'), *args], 10800 if smoke else 43200)
        checkpoints[arm] = verify_training(out, arm, smoke)
    if smoke:
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        env = dict(CUDA_VISIBLE_DEVICES=visible.split(',')[0] if visible else '0', LIMIT='20', ALLOW_UNVERIFIED_OVERLAP='1', EVAL_DIR=os.environ['VLM_COCO1000'])
        nlls, scores = {}, []
        for arm, mode in [('x-route', 'single'), ('n-selfdistill', 'two_pass'), ('n-selfdistill', 'single')]:
            output = Path(CFG['campaign_root']) / 'eval' / f'{arm}-{mode}.json'
            assert not output.exists()
            run('coco-' + arm + '-' + mode, ['bash', str(REPO / 'devtools/paper_heldout_eval.slurm')], 1800, extra_env=dict(env, CHECKPOINT=str(checkpoints[arm]), OUTPUT=str(output), SELF_DISTILL_PATH=mode))
            score = json.loads(output.read_text())
            finite(score)
            assert len(score['rows']) == len({r['key'] for r in score['rows']}) == 20
            assert score['self_distill_path'] == mode and score['sdpa_backend'] == 'math'
            assert score['checkpoint'] == str(checkpoints[arm].resolve())
            if arm == 'x-route':
                assert len(score['image_depth_router']['keep_fraction_per_layer']) == 28
            else:
                nlls[mode] = score['aggregate']['caption_token_weighted_nll'][0]
            scores.append(dict(arm=arm, path=mode, output=str(output), sha256=sha(output)))
        assert nlls['single'] != nlls['two_pass']
        write(WORK / 'smoke-gate.json', dict(at=now(), status='passed', head=CFG['head'], formal_allowed=True, train_arms=arms, train_steps=4, train_gpus=4, scores=scores, self_distill_nll=nlls))
    freeze()
    phase, exit_code = 'completed', 0
except BaseException as error:
    error_class = type(error).__name__
    write(WORK / 'error-public.json', dict(at=now(), phase=phase, error_class=error_class, errno=getattr(error, 'errno', None), frames=[dict(file=Path(f.filename).name, line=f.lineno, function=f.name) for f in traceback.extract_tb(error.__traceback__)]))
finally:
    terminate()
    write(WORK / 'completion.json', dict(at=now(), status='passed' if exit_code == 0 else 'failed', phase=phase, exit_code=exit_code, child_exit_code=child_exit, error_class=error_class, head=CFG['head'], elapsed_seconds=time.monotonic() - started))
raise SystemExit(exit_code)
