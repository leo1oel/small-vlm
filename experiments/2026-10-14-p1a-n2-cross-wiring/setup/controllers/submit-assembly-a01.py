"""Submit the two approved CPU assembly jobs once, with immutable parent identities."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ID='2026-10-14-p1a-n2-cross-wiring'
CORE='579e71c75ebfce3601e2cf2353458844e201b165'
BASE=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai')
ROOT=BASE/'small-vlm-seed'
REPO=BASE/'small-vlm-launch-pr51-assembly-a01'
SETUP=REPO/'experiments'/ID/'setup'
CONTROL=ROOT/'setup'/ID/'a01'
BATCH=CONTROL/'submit-assembly-a01'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,v):
    with p.open('x') as f:
        json.dump(v,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
def git(*args): return subprocess.check_output(['git','-C',str(REPO),*args],text=True,timeout=60).strip()
def evidence():
    assert not any(p.exists() for p in (ROOT/'setup/STOP',CONTROL.parent/'STOP',CONTROL/'STOP',BATCH/'STOP'))
    inputs=read(SETUP/'assembly-inputs-a01.json');assert inputs['approved_core']==CORE
    for name,v in inputs['parents'].items():
        assert sha(v['verification_path'])==v['verification_sha256'] and sha(v['completion_path'])==v['completion_sha256']
        audit=read(v['verification_path']);terminal=read(v['completion_path'])
        assert audit['status']=='passed' and audit['global_step']==22667 and audit['world_size']==4 and audit['job_id']==v['job_id']
        assert audit['completion_sha256']==v['completion_sha256']
        assert terminal['status']=='completed' and terminal['exit_code']==0 and terminal['child_exit_code']==0
        model=audit['checkpoint_inventory']['checkpoint-22667']['model.safetensors']
        assert all(model[k]==v[k] for k in ('bytes','sha256','mtime_ns'))
        assert v['model_path']==audit['run']+'/checkpoint-22667/model.safetensors'
        p=Path(v['model_path']);st=p.stat();assert p.is_file() and not p.is_symlink() and st.st_size==v['bytes'] and st.st_mtime_ns==v['mtime_ns']
    for v in inputs['stage1'].values():
        p=Path(v['source']);st=p.stat();assert p.is_file() and not p.is_symlink() and st.st_size==v['bytes'] and st.st_mtime_ns==v['mtime_ns']

def validate(head):
    assert git('rev-parse','HEAD')==head and not git('status','--porcelain','--untracked-files=all')
    assert not git('diff','--name-only',CORE,head,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md')
    assert not BATCH.exists(),'controller consumed'
    review=read(SETUP/'assembly-review-a01.json');assert review['approved_core']==CORE
    for n,h in review['source_sha256'].items():assert sha(REPO/n)==h
    for n,h in review['manifest_sha256'].items():assert sha(SETUP/'manifests-assembly-a01'/n)==h
    evidence()
    for seed in (42,43):
        assert not (CONTROL/f'assembly-s{seed}-a01').exists()
        for arm in ('n2a','n2b'):
            for suffix in ('.safetensors','.json'):
                assert not (ROOT/'runs'/ID/'init'/f'{arm}-s{seed}{suffix}').exists()
    return review

def main(head):
    os.umask(0o077);review=validate(head);BATCH.mkdir(parents=True)
    write(BATCH/'invoked.json',{'launch_commit':head,'approved_core':CORE,'controller_sha256':sha(__file__),'invoked_epoch':time.time(),'no_auto_retry':True,'shape':{'gpus':0,'cpus':8,'memory_mib':65536,'workers':1},'count':2})
    receipts=[]
    for seed in (42,43):
        evidence();assert git('rev-parse','HEAD')==head and not git('status','--porcelain','--untracked-files=all')
        attempt=f'assembly-s{seed}-a01';dest=CONTROL/attempt;dest.mkdir()
        manifest=SETUP/'manifests-assembly-a01'/(attempt+'.yaml');assert sha(manifest)==review['manifest_sha256'][manifest.name]
        command=['/usr/local/bin/mlx','job','submitv2','--path',str(manifest)]
        write(dest/'submission-attempt.json',{'attempt':attempt,'launch_commit':head,'approved_core':CORE,'manifest_sha256':sha(manifest),'command':command,'started_epoch':time.time()})
        try:
            r=subprocess.run(command,capture_output=True,text=True,timeout=180)
            with (dest/'submission.private.log').open('x') as f:f.write(r.stdout+r.stderr)
            ids=list(dict.fromkeys(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',r.stdout+r.stderr)))
            rec={'attempt':attempt,'seed':seed,'job_id':ids[0] if len(ids)==1 else None,'launch_commit':head,'approved_core':CORE,'manifest_sha256':sha(manifest),'status':'submitted' if r.returncode==0 and len(ids)==1 else 'failed_or_ambiguous','exit_code':r.returncode,'submitted_epoch':time.time()}
            write(dest/'submission.json',rec)
        except BaseException as e:
            write(dest/'submission-error.json',{'error_class':type(e).__name__,'outcome':'unknown; inspect actual receipts; no controller retry'})
            raise SystemExit('submission outcome unknown') from None
        print(json.dumps(rec),flush=True);assert rec['status']=='submitted';receipts.append(rec)
    write(BATCH/'completion.json',{'status':'submitted','count':2,'submissions':receipts,'ended_epoch':time.time()})

if __name__=='__main__':
    assert len(sys.argv) in (2,3) and re.fullmatch(r'[0-9a-f]{40}',sys.argv[1])
    if len(sys.argv)==3:
        assert sys.argv[2]=='--validate';validate(sys.argv[1]);print(json.dumps({'status':'passed','mode':'read_only_source_parent_and_manifest_validation'}))
    else:main(sys.argv[1])
