"""Submit the four approved PR51 formal runs exactly once after the original full smoke."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
sys.dont_write_bytecode = True

ID='2026-10-14-p1a-n2-cross-wiring'
CORE='579e71c75ebfce3601e2cf2353458844e201b165'
BASE=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai')
ROOT=BASE/'small-vlm-seed'
REPO=BASE/'small-vlm-launch-pr51-formal-20261018-a01'
SETUP=REPO/'experiments'/ID/'setup'
CONTROL=ROOT/'setup'/ID/'a01'
BATCH=CONTROL/'submit-formal-20261018-a01'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,v):
    with p.open('x') as f:
        json.dump(v,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
def git(*args): return subprocess.check_output(['git','-C',str(REPO),*args],text=True,timeout=60).strip()
def evidence():
    assert not any(p.exists() for p in (ROOT/'setup/STOP',CONTROL.parent/'STOP',CONTROL/'STOP',BATCH/'STOP'))
    sys.path.insert(0,str(SETUP));from formal_gate_a01 import check;check(SETUP)
    inputs=read(SETUP/'smoke-gpu-inputs-a01.json');assert inputs['approved_core']==CORE
    for seed,v in inputs['portals'].items():
        p=Path(v['completion_path']);assert sha(p)==v['completion_sha256'];c=read(p)
        assert c['job_id']==v['job_id'] and c['status']=='passed' and c['phase']=='completed' and c['exit_code']==0
        for name,h in c['artifact_sha256'].items():assert Path(name).name==name and '.private.' not in name and sha(p.parent/name)==h
    for name,v in inputs['outputs'].items():
        p=Path(v['path']);st=p.stat();assert p.is_file() and not p.is_symlink() and st.st_size==v['bytes'] and st.st_mtime_ns==v['mtime_ns']
    assert sha(inputs['dataset']['completion_path'])==inputs['dataset']['completion_sha256']

def validate(head):
    assert git('rev-parse','HEAD')==head and not git('status','--porcelain','--untracked-files=all')
    assert not git('diff','--name-only',CORE,head,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md',':!devtools/eval_capeval_judge.py',':!tests/test_capeval_judge_retry.py')
    assert not BATCH.exists(),'controller consumed'
    review=read(SETUP/'formal-review-a01.json');assert review['approved_core']==CORE
    for n,h in review['source_sha256'].items():assert sha(REPO/n)==h
    for n,h in review['manifest_sha256'].items():assert sha(SETUP/'manifests-formal-a01'/n)==h
    evidence()
    for seed in (42,43):
        for arm in ('n2a','n2b'):
            assert not (CONTROL/f'formal-{arm}-s{seed}-20261018-a01').exists()
            campaign_arm={'n2a':'n2a-sig-tower-ndist-lm','n2b':'n2b-ndist-tower-sig-lm'}[arm]
            root=ROOT/'runs'/ID
            assert not (root/campaign_arm/'0.6b'/f's{seed}'/'cosine').exists()
            assert not (root/'eval'/f'{arm}-s{seed}').exists()
    return review

def main(head):
    os.umask(0o077);review=validate(head);BATCH.mkdir(parents=True)
    write(BATCH/'invoked.json',{'launch_commit':head,'approved_core':CORE,'controller_sha256':sha(__file__),'invoked_epoch':time.time(),'no_auto_retry':True,'shape':{'gpus':4,'cpus':32,'memory_mib':512000,'workers':1},'count':4})
    receipts=[]
    for arm,seed in ((a,s) for a in ('n2a','n2b') for s in (42,43)):
        evidence();assert git('rev-parse','HEAD')==head and not git('status','--porcelain','--untracked-files=all')
        attempt=f'formal-{arm}-s{seed}-20261018-a01';dest=CONTROL/attempt;dest.mkdir()
        manifest=SETUP/'manifests-formal-a01'/(attempt+'.yaml');assert sha(manifest)==review['manifest_sha256'][manifest.name]
        command=['/usr/local/bin/mlx','job','submitv2','--path',str(manifest)]
        write(dest/'submission-attempt.json',{'attempt':attempt,'launch_commit':head,'approved_core':CORE,'manifest_sha256':sha(manifest),'command':command,'started_epoch':time.time()})
        try:
            r=subprocess.run(command,capture_output=True,text=True,timeout=180)
            with (dest/'submission.private.log').open('x') as f:f.write(r.stdout+r.stderr)
            ids=list(dict.fromkeys(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',r.stdout+r.stderr)))
            rec={'attempt':attempt,'seed':seed,'arm':arm,'job_id':ids[0] if len(ids)==1 else None,'launch_commit':head,'approved_core':CORE,'manifest_sha256':sha(manifest),'status':'submitted' if r.returncode==0 and len(ids)==1 else 'failed_or_ambiguous','exit_code':r.returncode,'submitted_epoch':time.time()}
            write(dest/'submission.json',rec)
        except BaseException as e:
            write(dest/'submission-error.json',{'error_class':type(e).__name__,'outcome':'unknown; inspect actual receipts; no controller retry'})
            raise SystemExit('submission outcome unknown') from None
        print(json.dumps(rec),flush=True);assert rec['status']=='submitted';receipts.append(rec)
    write(BATCH/'completion.json',{'status':'submitted','count':4,'submissions':receipts,'ended_epoch':time.time()})

if __name__=='__main__':
    assert len(sys.argv) in (2,3) and re.fullmatch(r'[0-9a-f]{40}',sys.argv[1])
    if len(sys.argv)==3:
        assert sys.argv[2]=='--validate';validate(sys.argv[1]);print(json.dumps({'status':'passed','mode':'read_only_source_parent_and_manifest_validation'}))
    else:main(sys.argv[1])
