"""Collect all prescribed SMA66 smoke evidence, with no scheduler or model work."""
from pathlib import Path
import base64,datetime,hashlib,json,subprocess

D=Path(__file__).parent;dep=json.loads((D/'deployment-formal-a05.json').read_text());S=dep['setup']
program=r'''
from pathlib import Path
import base64,datetime,hashlib,json,sys,math
x=json.load(sys.stdin);exec(x['validator_source']);S=Path(x['setup']);sys.dont_write_bytecode=True;sys.path.insert(0,str(S))
from contract import HEAD,ID,ARMS,validate_initial_anchors,validate_release,sha
R=S.parents[2];assert R.name=='small-vlm-seed';root=R/'setup'/ID
anchor_dependencies={}
for arm in ['n-twopass','n-reader-sep']:
 W=root/'a01-anchors/jobs'/('anchor-'+arm+'-a01')/'worker'
 for n in ['completion.json','anchor-gate.json']:anchor_dependencies[str(W/n)]=sha(W/n)
validate_initial_anchors(dict(root=str(R),anchor_dependencies=anchor_dependencies))
gate=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='passed',head=HEAD,seed=42,formal_allowed=True,failed_smokes=[],arms={},public_receipt_sha256={},anchor_dependencies=anchor_dependencies)
for arm in ARMS:
 T=root/'a02-training/jobs'/('smoke-'+arm+'-a02')/'worker';E=root/'a03-smoke-eval/jobs'/('smoke-eval-'+arm+'-a03')/'worker';J=root/'a04-smoke-judge/jobs'/('judge-'+arm+'-a04')/'worker'
 assert not (T/('train-'+arm+'-stop.json')).exists()
 reports={}
 for folder,names in [(T,['completion.json','training-gate.json',arm+'-training-verification.json']),(E,['completion.json','evaluation-validation.json','processor-validation.json']),(J,['completion.json','judge-validation.json'])]:
  for name in names:
   path=folder/name;report=json.loads(path.read_text());assert report['status']=='passed'
   if name=='completion.json':assert report['exit_code']==0 and report['head']==HEAD
   gate['public_receipt_sha256'][str(path)]=sha(path);reports[(folder,name)]=report
   checkpoint=json.loads((E/'evaluation-validation.json').read_text())['source_checkpoint'] if name=='processor-validation.json' else None
   validate_result_files(report,name,checkpoint)
 training=reports[(T,'training-gate.json')];evaluation=reports[(E,'evaluation-validation.json')];judge=reports[(J,'judge-validation.json')]
 assert training['train_steps']==training['train_gpus']==4 and training['arm']==arm
 assert evaluation['samples']==evaluation['caption_count']==20 and evaluation['formal_allowed'] is False
 assert judge['samples']==20 and judge['passes']==1 and judge['arm']==arm and judge['head']==HEAD
 assert reports[(E,'processor-validation.json')]['original_parameters_equal'] is True
 errors=json.loads((Path(evaluation['output_dir'])/'judge/pass-1/judge_errors.json').read_text());assert errors['failed']==0
 loss=training['step1']['loss'];assert math.isfinite(loss) and loss>0
 gate['arms'][arm]=dict(status='passed',train_steps=4,train_gpus=4,samples=20,judge_passes=1,judge_failed=0,self_distill_path=evaluation['self_distill_path'],step1_loss=loss)
p=S/'release/full-smoke-gate.json';assert not p.exists();p.parent.mkdir(exist_ok=True)
with p.open('x') as f:json.dump(gate,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
for arm in ARMS:validate_release(dict(root=str(R),arm=arm,full_smoke_gate=str(p),full_smoke_gate_sha256=sha(p),step1_anchor=dict(row={'loss':gate['arms'][arm]['step1_loss']},keys=['loss'],tolerance=1e-4)))
b=p.read_bytes();print(json.dumps(dict(status='passed',name=str(p.relative_to(S)),path=str(p),bytes=len(b),sha256=sha(p),data=base64.b64encode(b).decode())))
'''
with (D/'collect-full-smoke-gate-a02.invoked').open('x') as f:f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
cmd="python3 -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(program.encode()).decode()+"\"))'"
p=subprocess.run(['ssh','-T','-o','BatchMode=yes','63662',cmd],input=json.dumps(dict(setup=S,validator_source=(D/'full-smoke-collector-a02/public_file_receipts.py').read_text())),capture_output=True,text=True,timeout=180)
(D/'full-smoke-collector-a02/transport.json').write_text(json.dumps(dict(exit_code=p.returncode,stdout_sha256=hashlib.sha256(p.stdout.encode()).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr.encode()).hexdigest()))+'\n')
assert p.returncode==0,'Gate collection incomplete; reconcile without replay'
r=json.loads(p.stdout);b=base64.b64decode(r.pop('data'));assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256'];out=D/'formal-training-a05'/r['name'];out.parent.mkdir(exist_ok=True)
with out.open('xb') as f:f.write(b)
(D/'full-smoke-gate-collection.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
