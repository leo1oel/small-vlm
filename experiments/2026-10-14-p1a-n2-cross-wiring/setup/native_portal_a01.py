"""One GPU per arm and seed; run the approved PORTAL connector initialization once."""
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
    seed = int(os.environ['VLM_PORTAL_SEED']); assert seed in (42, 43)
    arm = os.environ['VLM_PORTAL_ARM']; assert arm in ('n2a','n2b')
    campaign_arm = {'n2a':'n2a-sig-tower-ndist-lm','n2b':'n2b-ndist-tower-sig-lm'}[arm]
    attempt = f'portal-{arm}-s{seed}-a01'; work = CONTROL / attempt / 'worker'; work.mkdir()
    deadline = time.time() + 18000; active = None; phase = 'identity'; job = None; head = None
    outputs = {}; code = 2; error_class = None
    def stop():
        if time.time() >= deadline - 60: raise TimeoutError('PORTAL worker deadline')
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
        assert not git('diff','--name-only',CORE,head,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md')
        for n,h in review['source_sha256'].items(): assert sha(repo/n)==h
    def run(args, log, seconds):
        nonlocal active
        stop()
        with (work/(log+'.private.log')).open('x') as f:
            active = subprocess.Popen(args,cwd=repo,env=os.environ.copy(),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                end=min(deadline-60,time.time()+seconds)
                while active.poll() is None:
                    stop()
                    if time.time()>end: raise TimeoutError(log)
                    time.sleep(2)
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
        assert receipt['approved_core']==CORE and receipt['manifest_sha256']==sha(setup/'manifests-portal-a01'/(attempt+'.yaml'))
        review=read(setup/'portal-review-a01.json'); frozen()
        inputs=read(setup/'portal-inputs-a01.json'); assert inputs['approved_core']==CORE
        local=Path('/tmp/small-vlm-pr51-portal')/job; local.mkdir(parents=True)
        host=socket.gethostname().split('.')[0]; assert host not in ('n124-174-050','n124-173-212')
        assert os.environ.get('ARNOLD_WORKER_GPU')=='1' and os.environ.get('ARNOLD_WORKER_NUM')=='1'
        caches={k:str(local/n) for k,n in [('TMPDIR','tmp'),('TORCH_EXTENSIONS_DIR','torch'),('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('XDG_CACHE_HOME','cache'),('HF_MODULES_CACHE','hf-modules'),('MSC_CACHE_DIR','msc'),('CUDA_CACHE_PATH','cuda')]}
        for p in caches.values(): Path(p).mkdir()
        os.environ.update(caches,TMP=caches['TMPDIR'],TEMP=caches['TMPDIR'],PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(repo/'src')+':'+str(repo/'devtools'),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
        os.environ.update(VLM_RUNTIME_ROOT='/tmp/small-vlm-seed-runtime',VLM_VENV='/tmp/small-vlm-seed-runtime/venvs/small-vlm',VLM_RUNTIME_ARCHIVE=str(ROOT/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256=review['runtime_sha256'],VLM_APPROVED_COMMIT='54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1',VLM_SMOKE_DIR=str(work))
        write(work/'start.json',{'attempt':attempt,'job_id':job,'seed':seed,'host':socket.gethostname(),'launch_commit':head,'approved_core':CORE,'started_epoch':time.time(),'arm':arm,'shape':{'gpus':1,'cpus':8,'memory_mib':128000,'workers':1},'no_auto_retry':True})
        phase='runtime'; run(['/usr/bin/python3',str(setup/'runtime_stage.py'),'stage'],'runtime-stage.log',1200)
        python='/tmp/small-vlm-seed-runtime/venvs/small-vlm/bin/python'
        hardware="import json,torch;from pathlib import Path;assert torch.cuda.device_count()==1;p=torch.cuda.get_device_properties(0);u=str(p.uuid);assert 'H100' in p.name and u not in ('GPU-f20547d1-ef13-fcbb-6672-d8c0b52c3818','GPU-6ed5f78c-48c5-22ee-f058-5a66bc1ba898');Path("+repr(str(work/'hardware.json'))+").write_text(json.dumps({'name':p.name,'uuid':u,'count':1,'torch':torch.__version__,'cuda':torch.version.cuda}))"
        run([python,'-c',hardware],'hardware',180)
        phase='assembled_input_copy_and_hash'; item=inputs['assemblies'][str(seed)]; comp=Path(item['completion_path'])
        assert sha(comp)==item['completion_sha256']; c=read(comp)
        assert c['job_id']==item['job_id'] and c['status']=='passed' and c['phase']=='completed' and c['exit_code']==0
        for n,h in c['artifact_sha256'].items():
            assert Path(n).name==n and '.private.' not in n and sha(comp.parent/n)==h
        p=inputs['outputs'][f'{arm}-s{seed}.safetensors']; base=local/'assembled.safetensors'
        assert c['outputs'][f'{arm}-s{seed}.safetensors']['sha256']==p['sha256']
        verified=copy_verified(p['path'],base,p)
        data=inputs['dataset']; dp=Path(data['completion_path']); assert sha(dp)==data['completion_sha256']
        dr=read(dp); assert dr['status']=='verified' and len(dr['files'])==2116
        assert sha(Path(data['root'])/'manifests/pipeline-state.json')==dr['pipeline_state_sha256']
        # Reuse the verified canonical NAS corpus. No full-corpus download or staging repeat.
        for f in dr['files']:
            q=Path(data['root'])/f['path']; assert q.is_file() and q.stat().st_size==f['size_bytes']
        write(work/'inputs.json',{'status':'verified','assembly':verified,'assembly_completion_sha256':sha(comp),'dataset_completion_sha256':sha(dp),'dataset_files':2116,'dataset_transport':'existing verified NAS','no_dataset_download':True})
        out=local/'portal-output'/f'{arm}-s{seed}.safetensors'; out.parent.mkdir()
        os.environ.update(PORTAL_TARGET='connector',PORTAL_OUT=str(out),PORTAL_IMAGES='1024',PORTAL_RANK='512',PORTAL_KV_RANK='128',PORTAL_BASE=str(base),VLM_RECAP_WDS=data['root'],VLM_EXPERIMENT=ID,VLM_RUNS_ROOT=str(ROOT/'runs'),VLM_CHECKPOINTS=str(ROOT/'checkpoints'),VLM_HF_HOME=str(ROOT/'hf'),SLURM_JOB_ID=job,SLURM_CPUS_PER_TASK='8',VLM_OP=str(ROOT/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(ROOT/'private/runners-token'))
        args=[campaign_arm,'--size','0.6b','--seed',str(seed),'--root',str(ROOT/'runs'/ID),'--init-state',str(base)]
        # Original campaign dry-run checks the same --init-state plus --base-init-state contract.
        run([python,'devtools/campaign.py','portal',*args,'--target','connector','--base-init-state',str(base),'--out',str(out),'--images','1024','--rank','512','--kv-rank','128','--dry-run'],'portal-plan',120)
        frozen(); phase='portal'; run(['bash','devtools/portal_init.slurm',*args],'portal',7200)
        phase='validate_portal'; run([python,str(setup/'validate_portal_a01.py'),str(base),str(out),str(work/'portal-validation.json')],'validate-portal',1800)
        phase='publish'; dest=ROOT/'runs'/ID/'init'/f'{arm}-s{seed}-portal.safetensors'
        for p in (out,out.with_suffix('.json')):
            st=p.stat(); entry={'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':sha(p)}
            rec=copy_verified(p,dest if p==out else dest.with_suffix('.json'),entry);outputs[Path(rec['local_copy']).name]=rec
        frozen(); phase='completed'; code=0
    except BaseException as error:
        error_class=type(error).__name__
        code=error.code if isinstance(error,SystemExit) and isinstance(error.code,int) else 2
    finally:
        terminate()
        write(work/'completion.json',{'status':'passed' if code==0 else 'failed','phase':phase,'exit_code':code,'error_class':error_class,'job_id':job,'attempt':attempt,'seed':seed,'arm':arm,'launch_commit':head,'approved_core':CORE,'outputs':outputs,'ended_epoch':time.time(),'artifact_sha256':{p.name:sha(p) for p in work.iterdir() if p.is_file() and '.private.' not in p.name}})
        print(json.dumps({'attempt':attempt,'status':'passed' if code==0 else 'failed','phase':phase,'exit_code':code}),flush=True)
    return code

if __name__=='__main__': sys.exit(main())
