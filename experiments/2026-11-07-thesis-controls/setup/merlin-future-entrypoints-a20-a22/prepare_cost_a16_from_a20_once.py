"""Bind one six-path cost evaluation after its four actual training dependencies pass."""
from pathlib import Path
import base64,datetime,hashlib,json,subprocess

D=Path(__file__).parent;D65=Path('/tmp/small-vlm-sma65-20261108/a01');P=D/'cost-a16'
dep=json.loads((D/'deployment-cost-a16.json').read_text());S=Path(dep['setup']);Q=D/'anchor-package-a01'
base=json.loads((Q/'configs/anchor-n-twopass-a01.json').read_text())
c=dict(head=base['head'],kind='inference-cost',arm='inference-cost',gpus=1,cpus=8,memory_mib=128000,timeout_seconds=21600,images=100,seed=42,root=base['root'],repo=base['repo'],experiment=base['experiment'],approval_id=6718977979,control=str(S/'jobs/inference-cost-a16'),eval_dir=str(Path(base['root'])/'runs'/base['experiment']/'cost'),sources={f['name']:f['sha256'] for f in dep['files']},code_sources=base['code_sources'],training_completions={},paths=[])
for n in ['devtools/inference_cost.py','devtools/caption_gradient_geometry.py']:
 c['code_sources'][n]=hashlib.sha256(subprocess.check_output(['git','show',base['head']+':'+n],cwd=D/'pr-102')).hexdigest()
inputs=[]
specs=[('x-dist','single',D65,'comparator-package-v2/configs/comparator-x-dist-s42-a02.json'),('p+r-two-pass','two_pass',D65,'posteval-package-a02/configs/eval-n-twopass-sep-final-22667-a02.json'),('p+sep-two-pass','two_pass',D,'posteval-a20/configs/eval-n-twopass-rsep-final-22667-a20.json'),('p-none-two-pass','two_pass',D,'posteval-a20/configs/eval-n-none-twopass-final-22667-a20.json'),('r-sep','single',D65,'comparator-package-v2/configs/comparator-n-reader-sep-s42-a02.json'),('r-joint','single',D,'posteval-a20/configs/eval-n-reader-joint-final-22667-a20.json')]
expected={'x-dist':'x-dist-s42','p+r-two-pass':'n-twopass-sep','p+sep-two-pass':'n-twopass-rsep','p-none-two-pass':'n-none-twopass','r-sep':'n-reader-sep-s42','r-joint':'n-reader-joint'}
for label,path,root,source in specs:
 cfg=json.loads((root/source).read_text());local=root/Path(source).parts[0]/cfg['checkpoint_manifest'];raw=local.read_bytes();name='inputs/'+label+'.json';digest=hashlib.sha256(raw).hexdigest()
 assert digest==cfg['checkpoint_manifest_sha256'] and cfg['self_distill_path']==path and cfg['arm']==expected[label]
 c['paths'].append(dict(label=label,path=path,manifest=name,manifest_sha256=digest));inputs.append(dict(name=name,bytes=len(raw),sha256=digest,data=base64.b64encode(raw).decode()))
m=json.loads((Q/'manifests/anchor-n-twopass-a01.yaml').read_text());m['caption']=m['jobDefVersion']['name']='s66_cost_a16';m['jobDefVersion']['resource']['arnoldConfig']['roles'][0].update(gpu=1,cpu=8,memory=128000)
m['jobRunParams']['entrypointFullScript']='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 21600s /usr/bin/python3 '+str(S/'worker.py')+' '+str(S/'configs/inference-cost-a16.json')+'\n'
src=r'''
import base64,hashlib,json,sys
from pathlib import Path
x=json.load(sys.stdin);c=x['config'];S=Path(x['setup']);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.dont_write_bytecode=True;sys.path.insert(0,str(S));from contract_eval import training_targets,validate_training,shape;from submit import validate
c['dependencies']={}
for arm,(worker,head) in training_targets(c['root']).items():
 c['training_completions'][arm]=str(worker/'training-complete.json')
 for name in ['completion.json','training-complete.json','checkpoint-inventory.json','train-'+arm+'-post-warmup-gate.json',arm+'-training-verification.json']:
  c['dependencies'][str(worker/name)]=sha(worker/name)
 c['dependencies'][str(worker.parent/'submission.json')]=sha(worker.parent/'submission.json')
validate_training(c);shape(c)
files=x['files']
for name,value in [('configs/inference-cost-a16.json',c),('manifests/inference-cost-a16.yaml',x['manifest'])]:
 b=(json.dumps(value,indent=2,sort_keys=True)+'\n').encode();files.append(dict(name=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
assert all(not (S/f['name']).exists() for f in files)
for f in files:
 b=base64.b64decode(f['data']);assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256'];p=S/f['name'];p.parent.mkdir(exist_ok=True)
 with p.open('xb') as out:out.write(b)
validate(S/'configs/inference-cost-a16.json');print(json.dumps(dict(status='fresh-validated-not-submitted',files=files)))
'''
with (D/'prepare-cost-a16.invoked').open('x') as f:f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
cmd="python3 -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(src.encode()).decode()+"\"))'"
r=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','63662',cmd],input=json.dumps(dict(config=c,manifest=m,setup=str(S),files=inputs)),capture_output=True,text=True,timeout=240)
assert r.returncode==0,'preparation incomplete; reconcile without replay'
x=json.loads(r.stdout)
for f in x['files']:
 b=base64.b64decode(f.pop('data'));assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256'];p=P/f['name'];p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as out:out.write(b)
(D/'cost-a16-config.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(dict(status=x['status'],files=len(x['files']))))
