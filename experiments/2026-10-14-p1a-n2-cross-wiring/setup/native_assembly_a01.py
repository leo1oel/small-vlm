"""One CPU worker per approved seed; run the original two N2 assemblers once."""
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
    seed = int(os.environ['VLM_ASSEMBLY_SEED']); assert seed in (42, 43)
    attempt = f'assembly-s{seed}-a01'; work = CONTROL / attempt / 'worker'; work.mkdir()
    deadline = time.time() + 14400; active = None; phase = 'identity'; job = None; head = None
    outputs = {}; code = 2; error_class = None
    def stop():
        if time.time() >= deadline - 60: raise TimeoutError('CPU assembly deadline')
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
        with (work/log).open('x') as f:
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
        assert receipt['approved_core']==CORE and receipt['manifest_sha256']==sha(setup/'manifests-assembly-a01'/(attempt+'.yaml'))
        review=read(setup/'assembly-review-a01.json'); frozen()
        inputs=read(setup/'assembly-inputs-a01.json'); assert inputs['approved_core']==CORE
        local=Path('/tmp/small-vlm-pr51-assembly')/job; local.mkdir(parents=True)
        caches={k:str(local/n) for k,n in [('TMPDIR','tmp'),('TORCH_EXTENSIONS_DIR','torch'),('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('XDG_CACHE_HOME','cache')]}
        for p in caches.values(): Path(p).mkdir()
        os.environ.update(caches,TMP=caches['TMPDIR'],TEMP=caches['TMPDIR'],CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(repo/'src')+':'+str(repo/'devtools'),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
        os.environ.update(VLM_RUNTIME_ROOT='/tmp/small-vlm-seed-runtime',VLM_VENV='/tmp/small-vlm-seed-runtime/venvs/small-vlm',VLM_RUNTIME_ARCHIVE=str(ROOT/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256=review['runtime_sha256'],VLM_APPROVED_COMMIT='54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1',VLM_SMOKE_DIR=str(work))
        write(work/'start.json',{'attempt':attempt,'job_id':job,'seed':seed,'host':socket.gethostname(),'launch_commit':head,'approved_core':CORE,'started_epoch':time.time(),'shape':{'gpus':0,'cpus':8,'memory_mib':65536,'workers':1},'no_auto_retry':True})
        phase='runtime'; run(['/usr/bin/python3',str(setup/'runtime_stage.py'),'stage'],'runtime-stage.log',1200)
        phase='parent_model_copy_and_hash'; verified={}
        for arm in ('n-dist','x-sig'):
            key=f'{arm}-s{seed}'; p=inputs['parents'][key]
            assert sha(p['verification_path'])==p['verification_sha256'] and sha(p['completion_path'])==p['completion_sha256']
            audit=read(p['verification_path']); terminal=read(p['completion_path'])
            assert audit['status']=='passed' and audit['global_step']==22667 and audit['world_size']==4 and audit['job_id']==p['job_id']
            assert terminal['status']=='completed' and terminal['exit_code']==0 and terminal['child_exit_code']==0
            verified[key]=copy_verified(p['model_path'],local/arm/'model.safetensors',p)
        for name,p in inputs['stage1'].items(): verified['stage1/'+name]=copy_verified(p['source'],local/'stage1'/name,p)
        write(work/'inputs.json',{'status':'verified','files':verified,'parents_unchanged':True,'optimizer_bytes_required':False})
        python='/tmp/small-vlm-seed-runtime/venvs/small-vlm/bin/python'
        for arm in ('n2a','n2b'):
            frozen(); phase='assemble_'+arm; out=local/f'{arm}-s{seed}.safetensors'; assert not out.exists()
            args=[python,'devtools/campaign_init_state.py',arm]
            args+=['--lm',str(local/'n-dist'),'--tower',str(local/'x-sig')] if arm=='n2a' else ['--native',str(local/'n-dist'),'--stage1',str(local/'stage1'),'--lm',str(local/'x-sig')]
            run(args+['--out',str(out)],arm+'-assembly.log',1800)
            phase='validate_'+arm
            run([python,str(setup/'validate_assembly_a01.py'),arm,str(local),str(out),str(work/(arm+'-validation.json'))],arm+'-validation.log',1800)
            phase='publish_'+arm; dest=ROOT/'runs'/ID/'init'/out.name
            dest.parent.mkdir(parents=True,exist_ok=True)
            for p in (out,out.with_suffix('.json')):
                st=p.stat(); entry={'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':sha(p)}
                rec=copy_verified(p,dest if p==out else dest.with_suffix('.json'),entry)
                outputs[p.name]=rec
        frozen(); phase='completed'; code=0
    except BaseException as error:
        error_class=type(error).__name__
        code=error.code if isinstance(error,SystemExit) and isinstance(error.code,int) else 2
    finally:
        terminate()
        write(work/'completion.json',{'status':'passed' if code==0 else 'failed','phase':phase,'exit_code':code,'error_class':error_class,'job_id':job,'attempt':attempt,'seed':seed,'launch_commit':head,'approved_core':CORE,'outputs':outputs,'ended_epoch':time.time(),'artifact_sha256':{p.name:sha(p) for p in work.iterdir() if p.is_file() and '.private.' not in p.name}})
        print(json.dumps({'attempt':attempt,'status':'passed' if code==0 else 'failed','phase':phase,'exit_code':code}),flush=True)
    return code

if __name__=='__main__': sys.exit(main())
