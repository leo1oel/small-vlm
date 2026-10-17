"""Four-GPU PR51 formal training from verified PORTAL weights; no smoke or automatic evaluation."""
import math
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

ID = '2026-10-14-p1a-n2-cross-wiring'
CORE = '579e71c75ebfce3601e2cf2353458844e201b165'
ROOT = Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed')
CONTROL = ROOT / 'setup' / ID / 'a01'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()

def read(p): return json.loads(Path(p).read_text())
def write(p, v):
    with Path(p).open('x') as f:
        json.dump(v, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())

def main():
    os.umask(0o077)
    repo = Path(os.environ['REPO']); setup = repo / 'experiments' / ID / 'setup'
    seed = int(os.environ['VLM_FORMAL_SEED']); assert seed in (42, 43)
    arm = os.environ['VLM_FORMAL_ARM']; assert arm in ('n2a','n2b')
    campaign_arm = {'n2a':'n2a-sig-tower-ndist-lm','n2b':'n2b-ndist-tower-sig-lm'}[arm]
    attempt = f'formal-{arm}-s{seed}-20261018-a01'; work = CONTROL / attempt / 'worker'; work.mkdir()
    deadline = time.time() + 86400; active = None; phase = 'identity'; job = None; head = None
    outputs = {}; code = 2; error_class = None; last_child_exit_code = None
    def stop():
        if time.time() >= deadline - 60: raise TimeoutError('formal worker deadline')
        if any(p.exists() for p in (ROOT/'setup/STOP', CONTROL.parent/'STOP', CONTROL/'STOP', work.parent/'STOP')):
            raise RuntimeError('STOP requested')
    def terminate():
        if active is not None and active.poll() is None:
            try:
                os.killpg(active.pid, signal.SIGTERM); active.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL); active.wait(timeout=10)
            except ProcessLookupError: pass
    def interrupted(signum, _):
        terminate(); raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)
    def git(*args): return subprocess.check_output(['git','-C',str(repo),*args],text=True,timeout=60).strip()
    def frozen():
        stop()
        assert git('rev-parse','HEAD') == head
        assert not git('status','--porcelain','--untracked-files=all')
        assert not git('diff','--name-only',CORE,head,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md',':!devtools/eval_capeval_judge.py',':!tests/test_capeval_judge_retry.py')
        for n,h in review['source_sha256'].items(): assert sha(repo/n)==h
    def run(args, log, seconds):
        nonlocal active, last_child_exit_code
        stop()
        write(work/(log+'-started.json'),{'phase':phase,'at_epoch':time.time(),'job_id':job})
        with (work/(log+'.private.log')).open('x') as f:
            active = subprocess.Popen(args,cwd=repo,env=os.environ.copy(),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                end=min(deadline-60,time.time()+seconds)
                while active.poll() is None:
                    stop()
                    if time.time()>end: raise TimeoutError(log)
                    time.sleep(2)
                last_child_exit_code=active.returncode
                if active.returncode: raise RuntimeError('child exit '+str(active.returncode))
            finally: terminate()
        active=None
    def copy_verified(source, dest, expected):
        source=Path(source); before=source.stat()
        assert source.is_file() and not source.is_symlink()
        assert before.st_size==expected['bytes'] and before.st_mtime_ns==expected['mtime_ns']
        dest.parent.mkdir(parents=True,exist_ok=True); h=hashlib.sha256(); total=0
        with source.open('rb') as f, dest.open('xb') as out:
            for b in iter(lambda:f.read(8 << 20),b''):
                stop(); out.write(b); h.update(b); total+=len(b)
            out.flush(); os.fsync(out.fileno())
        after=source.stat()
        assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
        assert total==expected['bytes'] and h.hexdigest()==expected['sha256']
        assert sha(dest)==expected['sha256']
        return {'source':str(source),'local_copy':str(dest),'bytes':total,'sha256':h.hexdigest(),'source_mtime_ns':after.st_mtime_ns}
    try:
        receipt_path=work.parent/'submission.json'; end=time.time()+90
        while not receipt_path.exists() and time.time()<end: stop(); time.sleep(2)
        receipt=read(receipt_path); job=receipt['job_id']; head=receipt['launch_commit']
        assert re.fullmatch(r'[0-9a-f]{16}',job) and receipt['status']=='submitted' and receipt['attempt']==attempt
        assert receipt['approved_core']==CORE and receipt['manifest_sha256']==sha(setup/'manifests-formal-a01'/(attempt+'.yaml'))
        review=read(setup/'formal-review-a01.json'); frozen()
        inputs=read(setup/'smoke-gpu-inputs-a01.json'); assert inputs['approved_core']==CORE
        local=Path('/tmp/small-vlm-pr51-formal')/job; local.mkdir(parents=True)
        host=socket.gethostname().split('.')[0]; assert host not in ('n124-174-050','n124-173-212')
        assert os.environ.get('ARNOLD_WORKER_GPU')=='4' and os.environ.get('ARNOLD_WORKER_NUM')=='1'
        caches={k:str(local/n) for k,n in [('TMPDIR','tmp'),('TORCH_EXTENSIONS_DIR','torch'),('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('XDG_CACHE_HOME','cache'),('HF_MODULES_CACHE','hf-modules'),('MSC_CACHE_DIR','msc'),('CUDA_CACHE_PATH','cuda')]}
        for p in caches.values(): Path(p).mkdir()
        os.environ.update(caches,TMP=caches['TMPDIR'],TEMP=caches['TMPDIR'],PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(repo/'src')+':'+str(repo/'devtools'),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
        os.environ.update(VLM_RUNTIME_ROOT='/tmp/small-vlm-seed-runtime',VLM_VENV='/tmp/small-vlm-seed-runtime/venvs/small-vlm',VLM_RUNTIME_ARCHIVE=str(ROOT/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256=review['runtime_sha256'],VLM_APPROVED_COMMIT='54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1',VLM_SMOKE_DIR=str(work))
        write(work/'start.json',{'attempt':attempt,'job_id':job,'seed':seed,'host':socket.gethostname(),'launch_commit':head,'approved_core':CORE,'started_epoch':time.time(),'arm':arm,'shape':{'gpus':4,'cpus':32,'memory_mib':512000,'workers':1},'no_auto_retry':True})
        phase='runtime'; run(['/usr/bin/python3',str(setup/'runtime_stage.py'),'stage'],'runtime-stage.log',1200)
        python='/tmp/small-vlm-seed-runtime/venvs/small-vlm/bin/python'
        hardware="import json,torch;from pathlib import Path;assert torch.cuda.device_count()==4;ps=[torch.cuda.get_device_properties(i) for i in range(4)];assert all('H100' in p.name and p.total_memory>79_000_000_000 for p in ps);uu=[str(p.uuid).removeprefix('GPU-') for p in ps];assert len(set(uu))==4 and not set(uu)&{'f20547d1-ef13-fcbb-6672-d8c0b52c3818','6ed5f78c-48c5-22ee-f058-5a66bc1ba898'};Path("+repr(str(work/'hardware.json'))+").write_text(json.dumps({'names':[p.name for p in ps],'uuids':uu,'count':4,'torch':torch.__version__,'cuda':torch.version.cuda}))"
        run([python,'-c',hardware],'hardware',180)
        from formal_gate_a01 import check
        check(setup)
        phase='portal_input_copy_and_hash'; item=inputs['portals'][f'{arm}-s{seed}']; comp=Path(item['completion_path'])
        assert sha(comp)==item['completion_sha256']; c=read(comp)
        assert c['job_id']==item['job_id'] and c['status']=='passed' and c['phase']=='completed' and c['exit_code']==0
        for n,h in c['artifact_sha256'].items():
            assert Path(n).name==n and '.private.' not in n and sha(comp.parent/n)==h
        p=inputs['outputs'][f'{arm}-s{seed}-portal.safetensors']; base=local/'portal.safetensors'
        assert c['outputs'][f'{arm}-s{seed}-portal.safetensors']['sha256']==p['sha256']
        assert read(comp.parent/'portal-validation.json')['status']=='passed'
        verified=copy_verified(p['path'],base,p)
        data=inputs['dataset']; dp=Path(data['completion_path']); assert sha(dp)==data['completion_sha256']
        dr=read(dp); assert dr['status']=='verified' and len(dr['files'])==2116
        assert sha(Path(data['root'])/'manifests/pipeline-state.json')==dr['pipeline_state_sha256']
        phase='verified_worker_local_dataset'
        os.environ.update(VLM_NAS_RECAP=data['root'],VLM_DATA_RECEIPT=data['completion_path'],VLM_RECAP_WDS='/tmp/small-vlm-seed-data/encoder-recap-clean-v1',VLM_JOB_ID=job,VLM_WORKER_DIR=str(work))
        run(['/usr/bin/python3',str(setup/'stage_formal_dataset_a01.py'),'stage'],'dataset-stage',7200)
        run(['/usr/bin/python3',str(setup/'stage_formal_dataset_a01.py'),'verify'],'dataset-verify',300)
        write(work/'inputs.json',{'status':'verified','portal_model':verified,'portal_completion_sha256':sha(comp),'dataset_completion_sha256':sha(dp),'dataset_files':2116,'dataset_transport':'verified NAS to worker local disk','data_stage_sha256':sha(work/'data-stage.json'),'no_dataset_download':True})
        train_root=ROOT/'runs'/ID
        train_out=train_root/campaign_arm/'0.6b'/f's{seed}'/'cosine'
        assert not train_out.exists(), 'formal output already exists; never resume or overwrite'
        cp=train_out/'checkpoint-2000'
        os.environ.update(VLM_EXPERIMENT=ID,VLM_ARM=f'{campaign_arm}-s{seed}',VLM_RUNS_ROOT=str(ROOT/'runs'),VLM_CHECKPOINTS=str(ROOT/'checkpoints'),VLM_HF_HOME=str(ROOT/'hf'),SLURM_JOB_ID=job,SLURM_CPUS_PER_TASK='32',SLURM_JOB_NUM_NODES='1',SLURM_GPUS_ON_NODE='4',VLM_GPUS_PER_NODE='4',VLM_WANDB_MODE='online',WANDB_MODE='online',AUTO_REQUEUE='0',RESUME='0',RETURN_CHECKPOINTS='0',VLM_WORKER_DIR=str(work),VLM_STOP_AT=str(int(deadline-1800)),VLM_FORMAL_INIT_STATE=str(base))
        for k in ('VLM_SEGMENT_STEPS','VLM_SEGMENT_END_STEP','VLM_TORCHRUN_DRY','WORLD_SIZE','RANK','LOCAL_RANK'):
            assert not os.environ.get(k), 'unexpected inherited training override: '+k
        args=[campaign_arm,'--size','0.6b','--seed',str(seed),'--schedule','cosine','--mode','full','--root',str(train_root),'--init-state',str(base)]
        phase='verify-original-full-plan'
        plan_code="import json,subprocess;from pathlib import Path;p=json.JSONDecoder().raw_decode(subprocess.check_output("+repr([python,'devtools/campaign.py','show',*args,'--gpus','4'])+",text=True).lstrip())[0];assert p['max_steps']==2000 and p['segment_steps'] is None and p['world']==4 and p['nproc']==4 and p['grad_accum']==2 and p['token_budget']==8000 and p['out']=="+repr(str(train_out))+";assert {'trainer.unfreeze.train_language_model=false','trainer.unfreeze.train_vision_model=false','trainer.unfreeze.train_connector=true','trainer.learning_rate.connector_learning_rate=1e-3','trainer.milestone_save_steps=[0,500,1000,2000]'}.issubset(set(p['overrides']));Path("+repr(str(work/'campaign-plan.json'))+").write_text(json.dumps(p,indent=2))"
        run([python,'-c',plan_code],'verify-plan',120)
        frozen();check(setup)
        phase='train-2000-steps';run(['bash',str(setup/'merlin_formal_a01.sh'),'--train',*args],'train',deadline-time.time()-120)
        phase='validate-training'
        precision=read(train_out/'precision-contract.json');assert precision['master_weights']=='fp32 parameters' and precision['compute']=='bf16 autocast' and set(precision['trainable_elements_by_dtype'])=={'torch.float32'}
        checkpoints={}
        for step in (500,1000,2000):
            checkpoint=train_out/f'checkpoint-{step}';marker=read(checkpoint/'checkpoint_complete.json');state=read(checkpoint/'trainer_state.json')
            assert marker['global_step']==step and marker['world_size']==4 and state['global_step']==step and state['max_steps']==2000
            rows=[r for r in state['log_history'] if 'loss' in r]
            assert rows and rows[-1]['step']==step
            assert all(isinstance(r.get(k),(int,float)) and math.isfinite(r[k]) for r in rows for k in ('loss','grad_norm'))
            for n in ('model.safetensors','config.json','optimizer.pt','scheduler.pt','trainer_state.json'):
                assert (checkpoint/n).is_file() and (checkpoint/n).stat().st_size>0
            assert all((checkpoint/f'rng_state_{rank}.pth').is_file() and (checkpoint/f'energon_state_rank{rank}.pt').is_file() for rank in range(4))
            checkpoints[str(step)]={'path':str(checkpoint),'global_step':step,'world_size':4,'last_loss_row':rows[-1],'model_bytes':(checkpoint/'model.safetensors').stat().st_size,'model_sha256':sha(checkpoint/'model.safetensors'),'state_presence_verified':True,'full_state_bytes_hashed':False}
        write(work/'training-validation.json',{'status':'passed','steps':2000,'world_size':4,'precision':precision,'checkpoints':checkpoints,'eval_pending':True,'return_checkpoints_pending':True})
        outputs={'checkpoints':checkpoints,'evaluation_pending':True,'scope':'formal training only; original tier A and checkpoint return follow separately'}
        frozen(); phase='completed'; code=0
    except BaseException as error:
        error_class=type(error).__name__
        code=error.code if isinstance(error,SystemExit) and isinstance(error.code,int) else 2
    finally:
        terminate()
        write(work/'completion.json',{'status':'passed' if code==0 else 'failed','phase':phase,'exit_code':code,'error_class':error_class,'child_exit_code':last_child_exit_code,'job_id':job,'attempt':attempt,'seed':seed,'arm':arm,'launch_commit':head,'approved_core':CORE,'outputs':outputs,'ended_epoch':time.time(),'artifact_sha256':{p.name:sha(p) for p in work.iterdir() if p.is_file() and '.private.' not in p.name}})
        print(json.dumps({'attempt':attempt,'status':'passed' if code==0 else 'failed','phase':phase,'exit_code':code}),flush=True)
    return code

if __name__=='__main__': sys.exit(main())
