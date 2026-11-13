"""One explicit anchor submission with the released two-pool source budget."""
from pathlib import Path
import base64, datetime, hashlib, json, subprocess, sys

D=Path(__file__).parent; arm=sys.argv[1]
assert arm in ('n-twopass','n-reader-sep')
dep=json.loads((D/'anchor-deployment.json').read_text())
assert dep['status']=='deployed-validated-not-submitted' and dep['head']=='9acf895ea5568ef2976b2d59b98e28cb93f0d538'
S=dep['setup']; P=D/'anchor-package-a01'; stem='anchor-'+arm+'-a01'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
x=dict(setup=S,stem=stem,config_sha256=sha(P/'configs'/(stem+'.json')),manifest_sha256=sha(P/'manifests'/(stem+'.yaml')),budget_source=Path('/tmp/small-vlm-hf-delivery-20261108/preparation_budget.py').read_text())
preflight=r'''
from pathlib import Path
import datetime,hashlib,json,sys
x=json.load(sys.stdin);scope={'__name__':'budget_receipts'};exec(compile(x['budget_source'],'<preparation_budget>','exec'),scope)
root=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed')
budget=scope['audit'](root,8);assert budget['status']=='passed' and budget['limit']==16 and budget['source_pools_after_submission']<=2,'source preparation capacity is reserved'
p=root/'setup/hf-delivery-20261108/a06/jobs/upload-models-a06/nas-staging-complete.json'
x=json.loads(p.read_text());assert x['status']=='passed' and x['full_sha256_verified'] is True and x['nas_source_payload_reads_finished'] is True and x['strict_identity_reuse'] is True
assert x['files']==160 and x['bytes']==61397566567 and len(x['batches'])==16 and x['subsequent_source_access']=='stat only'
print(json.dumps(dict(status='passed',at=datetime.datetime.now(datetime.timezone.utc).isoformat(),hf_local_stage_receipt=str(p),hf_local_stage_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),new_job_source_streams=8,budget=budget)))
'''
def remote(code,data,timeout):
    cmd="python3 -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(code.encode()).decode()+"\"))'"
    return subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','63662',cmd],input=json.dumps(data),capture_output=True,text=True,timeout=timeout)
q=remote(preflight,x,60)
assert q.returncode==0,'NAS stage precondition failed; no submission or invocation marker created'
gate=json.loads(q.stdout)
record=D/'anchor-submissions'/arm;record.mkdir(parents=True,exist_ok=False)
(record/'nas-budget-release.json').write_text(json.dumps(gate,indent=2)+'\n')
(record/'invoked.json').write_text(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),**x))+'\n')
program=r'''
import hashlib,json,subprocess,sys
from pathlib import Path
x=json.load(sys.stdin);S=Path(x['setup']);C=S/'configs'/(x['stem']+'.json');M=S/'manifests'/(x['stem']+'.yaml');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(C)==x['config_sha256'] and sha(M)==x['manifest_sha256']
scope={'__name__':'budget_receipts'};exec(compile(x['budget_source'],'<preparation_budget>','exec'),scope)
budget=scope['audit']('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed',8);assert budget['status']=='passed' and budget['source_pools_after_submission']<=2,'source budget changed; no scheduler call'
sys.dont_write_bytecode=True;sys.path.insert(0,str(S));from submit import submit
r=submit(C);cfg=json.loads(C.read_text());done=Path(cfg['control'])/'worker/completion.json';native=None
if not done.exists():
 p=subprocess.run(['/usr/local/bin/mlx','job','get','--output','json',r['job_id']],capture_output=True,text=True,timeout=40)
 if p.returncode==0:
  d=json.JSONDecoder().raw_decode(p.stdout.lstrip())[0]['job_run'];meta=d.get('meta') or {};meta=json.loads(meta) if isinstance(meta,str) else meta
  native={k:d.get(k,meta.get(k)) for k in ['status','arnold_trial_status','arnold_trial_id']}
 else:native={'query_exit':p.returncode}
print(json.dumps(dict(status='submitted',receipt=r,native=native,control=cfg['control'],completion=json.loads(done.read_text()) if done.exists() else None)))
'''
p=remote(program,x,300)
(record/'transport.json').write_text(json.dumps(dict(exit_code=p.returncode,stdout_sha256=hashlib.sha256(p.stdout.encode()).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr.encode()).hexdigest()))+'\n')
rows=[json.loads(l) for l in p.stdout.splitlines() if l.startswith('{')]
for i,r in enumerate(rows):(record/('public-response-'+str(i)+'.json')).write_text(json.dumps(r,indent=2)+'\n')
assert p.returncode==0 and rows and rows[-1]['status']=='submitted','Unknown submission; reconcile without replay'
r=rows[-1];assert r['receipt']['config_sha256']==x['config_sha256'] and r['receipt']['manifest_sha256']==x['manifest_sha256']
(record/'submission.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
