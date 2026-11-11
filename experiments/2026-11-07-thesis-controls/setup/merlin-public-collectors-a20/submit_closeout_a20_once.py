"""One explicit prepared SMA66 closeout job; no loop or automatic retry."""
from pathlib import Path
import base64,datetime,hashlib,json,subprocess,sys

from closeout_selection import select
D=Path(__file__).parent;kind,arm=sys.argv[1:];folder,stem=select(kind,arm)
deployment_kind={'checkpoint-return-a10':'return-a10'}.get(kind,kind)
dep=json.loads((D/('deployment-'+deployment_kind+'.json')).read_text());P=D/folder;S=dep['setup'];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
record=D/'submissions'/kind/arm;assert not record.exists(),'Consumed or unknown submission: reconcile'
x=dict(setup=S,stem=stem,config_sha256=sha(P/'configs'/(stem+'.json')),manifest_sha256=sha(P/'manifests'/(stem+'.yaml')),budget_source=Path('/tmp/small-vlm-hf-delivery-20261108/preparation_budget.py').read_text())
preflight=r'''
from pathlib import Path
import hashlib,json,sys
x=json.load(sys.stdin);S=Path(x['setup']);C=S/'configs'/(x['stem']+'.json');M=S/'manifests'/(x['stem']+'.yaml');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(C)==x['config_sha256'] and sha(M)==x['manifest_sha256']
scope={'__name__':'budget_receipts'};exec(compile(x['budget_source'],'<preparation_budget>','exec'),scope);budget=scope['audit']('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed',8)
assert budget['status']=='passed','Another NAS preparation is reserved; no submission'
sys.dont_write_bytecode=True;sys.path.insert(0,str(S));from submit import validate
validate(C)
print(json.dumps(budget))
'''
def remote(code,timeout):
 cmd="python3 -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(code.encode()).decode()+"\"))'"
 return subprocess.run(['ssh','-T','-o','BatchMode=yes','63662',cmd],input=json.dumps(x),capture_output=True,text=True,timeout=timeout)
p=remote(preflight,120);assert p.returncode==0,'Preflight did not pass; no invocation marker or submission created'
budget=json.loads(p.stdout);record.mkdir(parents=True,exist_ok=False);(record/'nas-budget-release.json').write_text(json.dumps(budget,indent=2)+'\n')
(record/'invoked.json').write_text(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),kind=kind,arm=arm,config_sha256=x['config_sha256'],manifest_sha256=x['manifest_sha256']),indent=2)+'\n')
program=r'''
from pathlib import Path
import hashlib,json,subprocess,sys
x=json.load(sys.stdin);S=Path(x['setup']);C=S/'configs'/(x['stem']+'.json');M=S/'manifests'/(x['stem']+'.yaml');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(C)==x['config_sha256'] and sha(M)==x['manifest_sha256']
scope={'__name__':'budget_receipts'};exec(compile(x['budget_source'],'<preparation_budget>','exec'),scope);assert scope['audit']('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed',8)['status']=='passed'
sys.dont_write_bytecode=True;sys.path.insert(0,str(S));from submit import submit
r=submit(C);c=json.loads(C.read_text());done=Path(c['control'])/'worker/completion.json';native=None
if not done.exists():
 q=subprocess.run(['/usr/local/bin/mlx','job','get','--output','json',r['job_id']],capture_output=True,text=True,timeout=40)
 if q.returncode==0:
  j=json.JSONDecoder().raw_decode(q.stdout.lstrip())[0]['job_run'];m=j.get('meta') or {};m=json.loads(m) if isinstance(m,str) else m;native={k:j.get(k,m.get(k)) for k in ['status','arnold_trial_status','arnold_trial_id']}
 else:native={'query_exit':q.returncode}
print(json.dumps(dict(status='submitted',receipt=r,native=native,control=c['control'],completion=json.loads(done.read_text()) if done.exists() else None)))
'''
p=remote(program,300);(record/'transport.json').write_text(json.dumps(dict(exit_code=p.returncode,stdout_sha256=hashlib.sha256(p.stdout.encode()).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr.encode()).hexdigest()))+'\n')
rows=[json.loads(line) for line in p.stdout.splitlines() if line.startswith('{')]
for i,row in enumerate(rows):(record/('public-response-'+str(i)+'.json')).write_text(json.dumps(row,indent=2)+'\n')
assert p.returncode==0 and rows and rows[-1]['status']=='submitted','Submission unknown: reconcile, never replay'
r=rows[-1];assert r['receipt']['config_sha256']==x['config_sha256'] and r['receipt']['manifest_sha256']==x['manifest_sha256'];(record/'submission.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
