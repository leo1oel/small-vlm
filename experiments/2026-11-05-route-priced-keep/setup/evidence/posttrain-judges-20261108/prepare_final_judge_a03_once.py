"""Prepare one CPU judge only after its own final GPU outputs pass; never submits."""
import base64,datetime,hashlib,json,subprocess,sys
from pathlib import Path
D=Path(__file__).parent;arm=sys.argv[1];assert arm in ['x-route-priced-l009','x-route-priced-l015','x-route-priced-l024','x-route-priced-l015-held'];P=D/'posttrain-package';J=D/'final-judge-package-a03'
gstem='eval-'+arm+'-final-a02';base=json.loads((P/'configs'/(gstem+'.json')).read_text());dep=json.loads((D/'final-judge-a03-deployment.json').read_text());assert dep['status']=='passed';S=Path(dep['setup']);W=Path(base['control'])/'worker';stem='judge-'+arm+'-a03';E=Path(base['checkpoints'][0]['eval_dir']);assert base['checkpoints'][0]['step']==22667
codes=dict(base['code_sources'])
for name in ['devtools/eval_capeval_judge.slurm','devtools/eval_capeval_judge.py','devtools/op_secrets.py']:
 codes[name]=hashlib.sha256((D/'approved'/name).read_bytes()).hexdigest()
c=dict(head=base['head'],kind='tier-a-judge',arm=arm+'-s42',gpus=0,passes=3,limit=0,root=base['root'],repo=base['repo'],control=str(S/'jobs'/stem),eval_dir=str(E),captions=str(E/'capeval-captions.json'),gpu_completion=str(W/'completion.json'),evaluation_validation=str(W/'evaluation-22667-validation.json'),sources={f['name']:f['sha256'] for f in dep['files']},code_sources=codes)
m=json.loads((P/'manifests'/(gstem+'.yaml')).read_text());caption='svlm95_'+arm.removeprefix('x-route-priced-')+'_judge';m['caption']=m['jobDefVersion']['name']=caption;role=m['jobDefVersion']['resource']['arnoldConfig']['roles'][0];role.update(gpu=0,cpu=4,memory=32000);role.pop('gpuv',None)
m['jobRunParams']['entrypointFullScript']='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 43200s /usr/bin/python3 '+str(S/'worker.py')+' '+str(S/'configs'/(stem+'.json'))+'\n'
src=r'''
import base64,hashlib,json,sys
from pathlib import Path
x=json.load(sys.stdin);c=x['config'];m=x['manifest'];S=Path(x['setup']);stem=x['stem'];W=Path(c['gpu_completion']).parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
d=json.loads((W/'completion.json').read_text());assert d['status']=='passed' and d['exit_code']==0 and d['head']==c['head']
v=json.loads(Path(c['evaluation_validation']).read_text());assert v['status']=='passed' and v['step']==22667 and v['self_distill_path']=='single' and v['caption_count']==300
for f in v['files']:assert sha(f['path'])==f['sha256']
outer=json.loads((W/'evaluation-validation.json').read_text());assert outer['status']=='passed' and outer['profile']=='final'
probe=json.loads((W/'probe-validation.json').read_text());assert probe['status']=='passed' and probe['images']==200
c['dependencies']={str(p):sha(p) for p in [W/'completion.json',Path(c['evaluation_validation']),W/'evaluation-validation.json',W/'probe-validation.json',W.parent/'submission.json']}
cp=S/'configs'/(stem+'.json');mp=S/'manifests'/(stem+'.yaml');assert not cp.exists() and not mp.exists()
for p,v in [(cp,c),(mp,m)]:
 with p.open('x') as out:json.dump(v,out,indent=2,sort_keys=True);out.write('\n')
sys.dont_write_bytecode=True;sys.path.insert(0,str(S));from submit import validate
validate(cp)
print(json.dumps(dict(status='fresh-validated-not-submitted',arm=c['arm'],files=[dict(name=str(p.relative_to(S)),sha256=sha(p),bytes=p.stat().st_size,data=base64.b64encode(p.read_bytes()).decode()) for p in [cp,mp]])))
'''
with (D/('prepare-final-judge-a03-'+arm+'.invoked')).open('x') as f:f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
cmd="python3 -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(src.encode()).decode()+"\"))'"
p=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','63662',cmd],input=json.dumps(dict(config=c,manifest=m,setup=str(S),stem=stem)),capture_output=True,text=True,timeout=180)
assert p.returncode==0,'preparation incomplete; reconcile without replay'
x=json.loads(p.stdout)
for f in x['files']:
 b=base64.b64decode(f.pop('data'));assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256'];p=J/f['name'];p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as out:out.write(b)
(D/('final-judge-a03-'+arm+'-config.json')).write_text(json.dumps(x,indent=2)+'\n');print(json.dumps({k:v for k,v in x.items() if k!='files'}))
