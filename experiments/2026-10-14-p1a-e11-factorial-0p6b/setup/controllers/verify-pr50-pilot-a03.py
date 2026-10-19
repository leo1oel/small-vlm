#!/usr/bin/env python3
"""Read-only revalidation of actual pilot evidence; create one public audit receipt."""
import ast
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import time

BASE = Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai')
SCRATCH = BASE / 'small-vlm-seed'
EXPERIMENT = '2026-10-14-p1a-e11-factorial-0p6b'
REPO = BASE / 'small-vlm-launch-pr50-a03'
SETUP = REPO / 'experiments' / EXPERIMENT / 'setup'
ROOT = SCRATCH / 'setup' / EXPERIMENT / 'a03'
WORKER = ROOT / 'identity-smoke-x-dist-s42-a03/worker'
SMOKE = SCRATCH / 'runs' / (EXPERIMENT + '-launch-smoke-a03')
AUDIT = ROOT / 'pilot-verification-20261016T1614Z.json'
READY_SHA = '000abc21bc2edcee497971b24da6f7f0d0078d7072f74df44cce3b03d6b7337b'
JOB = '69f17e0385cc6aec'
HEAD = 'f312b0d3cb4d1d304d0446a31b7d0443719c0906'
CORE = '0b42da3877cccc7e6d3770793d2fc101b8dbf217'
ARMS = ('x-dist', 'x-none', 'n-dist', 'n-none', 'x-sig')

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def stopped():
    require(not any(p.exists() for p in (SCRATCH/'setup/STOP', ROOT.parent/'STOP', ROOT/'STOP', WORKER.parent/'STOP')), 'STOP requested')

def verify():
    stopped()
    ready_path = WORKER / 'pilot-ready.json'
    require(sha(ready_path) == READY_SHA, 'actual ready receipt changed')
    ready = read(ready_path)
    require(ready['status'] == 'passed' and ready['job_id'] == JOB and ready['launch_commit'] == HEAD and ready['approved_commit'] == CORE, 'pilot identity mismatch')
    require(ready['formal_arm'] == 'x-dist' and ready['formal_seed'] == 42 and ready['smoke4_complete'] is False and ready['operator_early_formal_authorized'] is True, 'pilot scope mismatch')
    require(sha(WORKER.parent/'submission.json') == '3b8a6e372b43f2a33a2137761c3a7ae25635e6caee9611e697de0bd1004773be', 'pilot submission changed')
    start = read(WORKER/'start.json')
    require(start['job_id'] == JOB and start['native_ids']['ARNOLD_TRIAL_ID'] == '303739063' and start['launch_commit'] == HEAD and start['approved_core'] == CORE, 'worker identity mismatch')
    require(start['shape'] == {'nodes':1,'gpus':4,'cpus':32,'memory_mib':512000} and start['training'] == {'steps':22667,'gradient_accumulation':2,'tokens_per_rank':8000}, 'worker scientific shape mismatch')
    for name, expected in start['source_sha256'].items():
        require(sha(SETUP/name) == expected, 'worker source changed')
    require(sha(REPO/'devtools/clusters/merlin.sh') == start['profile_sha256'], 'profile changed')
    for path, expected in ready['evidence_sha256'].items():
        require(Path(path).parent == WORKER and sha(path) == expected, 'bound pilot evidence changed')
    require(set(Path(p).name for p in ready['evidence_sha256']) == {'identity-diagnosis.json','launch-smoke-training.json','launch-smoke-evaluation.json','hardware.json','data-stage.json','inputs.json'}, 'missing ready evidence')
    data = read(WORKER/'data-stage.json')
    require(data['status'] == 'verified' and data['file_count'] == 2116 and data['total_bytes'] == 575135408302, 'local data receipt incomplete')
    identity = read(WORKER/'identity-diagnosis.json')
    require(identity['old_source_training_executed'] is False and identity['old_source_modified'] is False, 'old source executed or changed')
    training = read(WORKER/'launch-smoke-training.json')
    require(set(training) == set(ARMS), 'five arms required')
    files = dict(ready['evidence_sha256'])
    files[str(ready_path)] = READY_SHA
    arm_summary = {}
    for arm in ARMS:
        d = training[arm]
        checkpoint = SMOKE / EXPERIMENT / arm / '0.6b/s42/cosine-smoke/checkpoint-4'
        require(d['checkpoint'] == str(checkpoint) and d['status'] == 'passed' and d['global_step'] == 4 and d['world_size'] == 4, 'arm checkpoint identity')
        state, marker = read(checkpoint/'trainer_state.json'), read(checkpoint/'checkpoint_complete.json')
        rows = [r for r in state['log_history'] if 'loss' in r]
        require(state['global_step'] == 4 and marker['global_step'] == 4 and marker['world_size'] == 4, 'checkpoint step/ranks mismatch')
        require(rows == d['loss_records'] and [r['step'] for r in rows] == [1,2,3,4], 'real full precision loss rows mismatch')
        require(all(type(r.get(k)) in (int,float) and math.isfinite(r[k]) for r in rows for k in ('loss','grad_norm')), 'nonfinite loss/grad')
        required = {'model.safetensors','optimizer.pt','scheduler.pt','trainer_state.json','checkpoint_complete.json'} | {f'rng_state_{r}.pth' for r in range(4)} | {f'energon_state_rank{r}.pt' for r in range(4)}
        inventory = {str(p) for p in checkpoint.iterdir() if p.is_file()}
        require(inventory == set(d['files_sha256']) and required <= {Path(p).name for p in inventory}, 'checkpoint inventory incomplete')
        files.update(d['files_sha256'])
        precision_path = checkpoint.parent/'precision-contract.json'
        precision = read(precision_path)
        require(precision['master_weights'] == 'fp32 parameters' and precision['compute'] == 'bf16 autocast' and set(precision['trainable_elements_by_dtype']) == {'torch.float32'} and precision['trainable_elements_by_dtype']['torch.float32'] > 0, 'original fp32 master contract mismatch')
        files[str(precision_path)] = sha(precision_path)
        arm_summary[arm] = {'global_step':4,'world_size':4,'loss_records':rows,'checkpoint_files':len(inventory),'precision_contract':precision}
    evaluation = read(WORKER/'launch-smoke-evaluation.json')
    require(evaluation['status'] == 'passed', 'evaluation did not pass')
    output = SMOKE / 'eval-x-dist'
    require(set(evaluation['output_sha256']) == {str(p) for p in output.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl')}, 'evaluation inventory changed')
    files.update(evaluation['output_sha256'])
    # Re-run only the original pure validation functions, never evaluation or judging.
    validator = SETUP/'launch_smoke_validation.py'
    require(sha(validator) == 'e3dee333786ba4a6996e61cea8d359b91af1bc7a4fd1277f401ab0e65ff8ddfd', 'original validator changed')
    module = ast.parse(validator.read_text())
    pure = ast.Module(body=[n for n in module.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef))], type_ignores=[])
    scope = {}
    exec(compile(pure,str(validator),'exec'),scope)
    os.environ.update(VLM_BENCHMARKS=str(SCRATCH/'benchmarks'), VLM_COCO1000=str(SCRATCH/'benchmarks/paper-heldout-20261002-coco-val1000'), CHECKPOINT=training['x-dist']['checkpoint'], CAPTIONS=str(output/'capeval-captions.json'), MODEL_NAME=EXPERIMENT+'-x-dist-launch-smoke-a03')
    require(scope['validate_eval'](output) == evaluation['eval'] and scope['validate_judge'](output/'judge/pass-1') == evaluation['judge'], 'original eval/judge revalidation mismatch')
    metadata = {}
    def check_one(item):
        stopped()
        path, expected = item
        p = Path(path)
        require(p.is_file() and not p.is_symlink(), 'evidence must be a regular file')
        before = p.stat()
        actual = sha(p)
        after = p.stat()
        require((before.st_size,before.st_mtime_ns) == (after.st_size,after.st_mtime_ns) and actual == expected, 'evidence hash mismatch: '+p.name)
        return path, {'sha256':actual,'size':after.st_size,'mtime_ns':after.st_mtime_ns}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for path, row in pool.map(check_one, files.items()):
            metadata[path] = row
            print(json.dumps({'verified_file':Path(path).name,'verified_count':len(metadata),'total_files':len(files)}), flush=True)
    stopped()
    require(sha(ready_path) == READY_SHA, 'ready changed during full validation')
    return {'schema':'small-vlm-pr50-pilot-verification/v1','status':'passed','job_id':JOB,'trial_id':'303739063','launch_commit':HEAD,'approved_commit':CORE,'pilot_ready_sha256':READY_SHA,'arms':arm_summary,'evaluation':evaluation['eval'],'judge':evaluation['judge'],'historical_identity_cause':identity['historical_cause'],'reproduced_now':identity['reproduced_now'],'verified_files':metadata,'file_count':len(metadata),'verified_bytes':sum(v['size'] for v in metadata.values()),'verified_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}

if __name__ == '__main__':
    os.umask(0o077)
    require(not AUDIT.exists(), 'audit already exists; do not rerun')
    result = verify()
    with AUDIT.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    print(json.dumps({'status':result['status'],'audit':str(AUDIT),'sha256':sha(AUDIT),'file_count':result['file_count'],'verified_bytes':result['verified_bytes']}),flush=True)
