#!/usr/bin/env python3
"""Submit only missing nine approved a03 runs after actual pilot validation. No retries."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

os.umask(0o077)
BASE = Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai')
SCRATCH = BASE/'small-vlm-seed'
EXPERIMENT = '2026-10-14-p1a-e11-factorial-0p6b'
CORE = '0b42da3877cccc7e6d3770793d2fc101b8dbf217'
HEAD = 'f312b0d3cb4d1d304d0446a31b7d0443719c0906'
REPO = BASE/'small-vlm-launch-pr50-a03'
SETUP = REPO/'experiments'/EXPERIMENT/'setup'
ROOT = SCRATCH/'setup'/EXPERIMENT/'a03'
PILOT = ROOT/'identity-smoke-x-dist-s42-a03'
JOB = '69f17e0385cc6aec'
BATCH = ROOT/'remainder-submit-a03'
AUDIT = ROOT/'pilot-verification-20261016T1614Z.json'
AUDIT_SHA = '8955b86439e97e28c2ea54e67a56a0b4feddc3be1f1cd92b88b00650995be7af'
READY_SHA = '000abc21bc2edcee497971b24da6f7f0d0078d7072f74df44cce3b03d6b7337b'
GATE_SHA = 'ef757bc4fe377df21f649fc8c294fc07085faa63cece76fbe9c4d4effbb7072e'
REVIEW_SHA = 'a20f28053c24aba8a4792ab4a7a0feefa061c3e846867e0b2e2f9b58acec57fe'
RUNS = [('x-dist',43),('x-none',42),('x-none',43),('n-dist',42),('n-dist',43),('n-none',42),('n-none',43),('x-sig',42),('x-sig',43)]

def require(condition, message):
    if not condition: raise ValueError(message)

def read(path): return json.loads(Path(path).read_text())

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

def now(): return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())

def create(path, data):
    with Path(path).open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())

def git(*args):
    return subprocess.check_output(['git','-C',str(REPO),*args],text=True,stderr=subprocess.DEVNULL,timeout=60,env={**os.environ,'GIT_OPTIONAL_LOCKS':'0'}).strip()

def stopped(attempt=None):
    paths=[SCRATCH/'setup/STOP',ROOT.parent/'STOP',ROOT/'STOP',BATCH/'STOP',PILOT/'STOP']
    if attempt: paths.append(ROOT/attempt/'STOP')
    require(not any(p.exists() for p in paths),'STOP requested')

def evidence_unchanged(audit):
    stopped()
    require(sha(PILOT/'worker/pilot-ready.json') == READY_SHA and sha(AUDIT) == AUDIT_SHA,'pinned pilot evidence changed')
    for path,row in audit['verified_files'].items():
        p=Path(path);s=p.stat()
        require(p.is_file() and not p.is_symlink() and s.st_size == row['size'] and s.st_mtime_ns == row['mtime_ns'],'verified evidence modified since full byte hash')
    for path,expected in read(PILOT/'worker/pilot-ready.json')['evidence_sha256'].items():
        require(sha(path) == expected,'pilot receipt changed')
    completion=PILOT/'worker/completion.json'
    if completion.exists():
        require(read(completion)['status'] == 'completed' and read(completion)['exit_code'] == 0,'pilot ended unsuccessfully; diagnose before remainder')

def validate():
    stopped()
    require(not BATCH.exists(),'batch controller already consumed or ambiguous')
    require(git('rev-parse','HEAD') == HEAD and not git('status','--porcelain','--untracked-files=all'),'immutable launch source changed')
    require(not git('diff','--name-only',CORE,'HEAD','--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md'),'approved core changed')
    require(sha(REPO/'uv.lock') == '47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560','runtime lock changed')
    require((SCRATCH/'private/runners-token').stat().st_mode&0o777 == 0o600,'private token permissions')
    require(sha(ROOT/'prelaunch-gate.json') == GATE_SHA,'original root gate changed')
    gate=read(ROOT/'prelaunch-gate.json')
    require(gate['approved_commit'] == CORE and gate['launch_commit'] == HEAD and gate['operator_early_formal_authorized'] is True and gate['smoke4_complete'] is False,'early-formal scope changed')
    for item in gate['evidence'].values():
        require(sha(item['path']) == item['sha256'],'original prerequisite evidence changed')
    require(sha(SETUP/'evidence/source-review-a03.json') == REVIEW_SHA,'source review changed')
    review=read(SETUP/'evidence/source-review-a03.json')
    for name,expected in review['source_sha256'].items():
        require(sha(SETUP/name) == expected,'reviewed helper changed')
    for name,expected in review['manifest_sha256'].items():
        require(sha(SETUP/'manifests-a03'/name) == expected,'reviewed manifest changed')
    spec=(REPO/'experiments'/EXPERIMENT/'README.md').read_text()
    require(re.search(r'^commit: *'+CORE+r' *$',spec,re.M) and re.search(r'^runner: *seed *$',spec,re.M),'recorded scientific approval mismatch')
    approval=read(SETUP/'evidence/reapproval-20261015T1951Z.json')
    require(approval['approved_commit'] == CORE and approval['approval_sync']['recorded_commit'] == CORE and 'exp:approved' in approval['pr']['labels'],'approval evidence missing')
    require(sha(PILOT/'submission.json') == '3b8a6e372b43f2a33a2137761c3a7ae25635e6caee9611e697de0bd1004773be','actual pilot submission changed')
    audit=read(AUDIT)
    require(sha(AUDIT) == AUDIT_SHA and audit['status'] == 'passed' and audit['job_id'] == JOB and audit['launch_commit'] == HEAD and audit['approved_commit'] == CORE and audit['pilot_ready_sha256'] == READY_SHA,'full pilot verification missing')
    require(set(audit['arms']) == {'x-dist','x-none','n-dist','n-none','x-sig'} and all(v['global_step'] == 4 and v['world_size'] == 4 for v in audit['arms'].values()),'five original four-step arms required')
    require(audit['evaluation']['coco_rows'] == 4 and audit['evaluation']['caption_count'] == 4 and audit['judge']['judged_images'] == 4 and audit['judge']['checklist_items'] == 158,'original evaluation/judge incomplete')
    evidence_unchanged(audit)
    query=subprocess.run(['/usr/local/bin/mlx','job','get','--output','json',JOB],capture_output=True,text=True,timeout=120)
    require(query.returncode == 0,'pilot native status unavailable')
    native=json.JSONDecoder().raw_decode(query.stdout.lstrip())[0]['job_run']
    meta=native.get('meta') or {}
    if isinstance(meta,str): meta=json.loads(meta)
    safe={k:native.get(k,meta.get(k)) for k in ('status','arnold_trial_status','arnold_trial_id')}
    require(str(safe['arnold_trial_id']) == '303739063' and safe['status'] in (8,4),'pilot no longer running or finished')
    missing,existing=[],[]
    require(len(RUNS) == 9 and len(set(RUNS)) == 9 and ('x-dist',42) not in RUNS,'pilot must never be resubmitted')
    for arm,seed in RUNS:
        attempt=f'{arm}-s{seed}-a03';dest=ROOT/attempt
        stopped(attempt)
        manifest=SETUP/'manifests-a03'/(attempt+'.yaml')
        if dest.exists():
            require((dest/'submission.json').is_file(),'existing attempt without receipt; unknown outcome')
            d=read(dest/'submission.json')
            require(d['status'] == 'submitted' and d['exit_code'] == 0 and re.fullmatch(r'[0-9a-f]{16}',d['job_id']) and d['job_id'] != JOB and d['attempt'] == attempt and d['launch_commit'] == HEAD and d['approved_commit'] == CORE and d['manifest_sha256'] == sha(manifest),'existing attempt cannot safely be skipped')
            existing.append(d)
        else:
            require(not (SCRATCH/'runs'/EXPERIMENT/arm/'0.6b'/f's{seed}'/'cosine').exists(),'existing formal output without submission; no overwrite')
            missing.append((arm,seed,attempt,manifest))
    require(len({d['job_id'] for d in existing}) == len(existing),'existing duplicate job identities')
    return audit,safe,missing,existing

def main():
    audit,native,missing,existing=validate()
    BATCH.mkdir()
    create(BATCH/'invoked.json',{'schema':'small-vlm-pr50-remainder-a03/v1','invoked_at_utc':now(),'controller_sha256':sha(__file__),'launch_commit':HEAD,'approved_commit':CORE,'pilot_job':JOB,'pilot_ready_sha256':READY_SHA,'verification_sha256':AUDIT_SHA,'pilot_native':native,'missing_attempts':[r[2] for r in missing],'existing_submissions':existing,'excluded_pilot_arm':'x-dist-s42','no_auto_retry':True})
    receipts=[]
    for arm,seed,attempt,manifest in missing:
        stopped(attempt);evidence_unchanged(audit)
        require(git('rev-parse','HEAD') == HEAD and not git('status','--porcelain','--untracked-files=all'),'immutable source changed during batch')
        require(sha(ROOT/'prelaunch-gate.json') == GATE_SHA,'root gate changed')
        require(sha(SETUP/'evidence/source-review-a03.json') == REVIEW_SHA,'source review changed during batch')
        require(sha(manifest) == read(SETUP/'evidence/source-review-a03.json')['manifest_sha256'][manifest.name],'manifest changed')
        require(not (SCRATCH/'runs'/EXPERIMENT/arm/'0.6b'/f's{seed}'/'cosine').exists(),'unexpected formal output; no duplicate')
        dest=ROOT/attempt;dest.mkdir()
        command=['/usr/local/bin/mlx','job','submitv2','--path',str(manifest)]
        create(dest/'submission-attempt.json',{'attempt':attempt,'arm':arm,'seed':seed,'launch_commit':HEAD,'approved_commit':CORE,'manifest_sha256':sha(manifest),'gate_sha256':GATE_SHA,'pilot_ready_sha256':READY_SHA,'pilot_verification_sha256':AUDIT_SHA,'command':command,'started_at_utc':now()})
        try:
            stopped(attempt)
            with (dest/'submission.log').open('xb') as f:
                result=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,timeout=180);f.flush();os.fsync(f.fileno())
            raw=(dest/'submission.log').read_text(errors='replace')
            ids=list(dict.fromkeys(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',raw)))
            receipt={'attempt':attempt,'arm':arm,'seed':seed,'job_id':ids[0] if len(ids)==1 else None,'job_ids':ids,'launch_commit':HEAD,'approved_commit':CORE,'manifest_sha256':sha(manifest),'gate_sha256':GATE_SHA,'pilot_ready_sha256':READY_SHA,'pilot_verification_sha256':AUDIT_SHA,'exit_code':result.returncode,'status':'submitted' if result.returncode==0 and len(ids)==1 else 'failed_or_ambiguous','submitted_at_utc':now()}
            create(dest/'submission.json',receipt)
        except Exception as error:
            create(dest/'submission-error.json',{'error_class':type(error).__name__,'outcome':'unknown; inspect receipts and platform; never rerun this controller'})
            raise SystemExit('submission outcome unknown; remainder stopped') from None
        print(json.dumps(receipt),flush=True)
        require(receipt['status'] == 'submitted','failed or ambiguous submission; remainder stopped')
        receipts.append(receipt)
    create(BATCH/'completion.json',{'status':'submitted_missing_runs','completed_at_utc':now(),'submissions':receipts,'previously_submitted':existing,'pilot_job':JOB,'launch_commit':HEAD,'approved_commit':CORE,'pilot_verification_sha256':AUDIT_SHA,'submitted_count':len(receipts),'total_formal_pairs':1+len(receipts)+len(existing)})

if __name__ == '__main__': main()
