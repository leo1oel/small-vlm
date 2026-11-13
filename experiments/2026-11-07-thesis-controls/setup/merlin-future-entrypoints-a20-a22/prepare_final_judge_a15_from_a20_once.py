"""Prepare a prescribed one-pass CPU judge after complete final GPU evaluation."""
import base64,datetime,hashlib,json,subprocess,sys
from pathlib import Path
D=Path(__file__).parent;label=sys.argv[1];assert label in ['n-twopass-rsep-s42-twopass','n-reader-joint-s42','n-none-twopass-s42-twopass'];J=D/'final-judge-a15'
P=D/'posteval-a20';arm={'n-twopass-rsep-s42-twopass':'n-twopass-rsep','n-reader-joint-s42':'n-reader-joint','n-none-twopass-s42-twopass':'n-none-twopass'}[label];gstem='eval-'+arm+'-final-22667-a20'
base=json.loads((P/'configs'/(gstem+'.json')).read_text());dep=json.loads((D/'deployment-final-judge-a15.json').read_text());S=Path(dep['setup']);W=Path(base['control'])/'worker';stem='judge-'+label+'-a15';E=Path(base['eval_dir'])
c=dict(head=base['head'],kind='tier-a-judge',experiment='2026-11-07-thesis-controls',owner_comment=6759855593,arm=label,gpus=0,passes=1,limit=0,root=base['root'],repo=base['repo'],control=str(S/'jobs'/stem),eval_dir=str(E),captions=str(E/'capeval-captions.json'),gpu_completion=str(W/'completion.json'),evaluation_validation=str(W/'evaluation-validation.json'),sources={f['name']:f['sha256'] for f in dep['files']},code_sources=base['code_sources'])
m=json.loads((P/'manifests'/(gstem+'.yaml')).read_text());caption='s66_'+{'n-twopass-rsep':'psep','n-reader-joint':'rjoint','n-none-twopass':'pnone'}[arm]+'_judge_final';m['caption']=m['jobDefVersion']['name']=caption;role=m['jobDefVersion']['resource']['arnoldConfig']['roles'][0];role.update(gpu=0,cpu=4,memory=32000);role.pop('gpuv')
m['jobRunParams']['entrypointFullScript']='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 43200s /usr/bin/python3 '+str(S/'worker.py')+' '+str(S/'configs'/(stem+'.json'))+'\n'
src=r'''
import base64,hashlib,json,sys
from pathlib import Path
x=json.loads(sys.stdin.read());c=x['config'];m=x['manifest'];S=Path(x['setup']);stem=x['stem'];W=Path(c['gpu_completion']).parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
d=json.loads((W/'completion.json').read_text());assert d['status']=='passed' and d['exit_code']==0 and d['head']==c['head']
v=json.loads((W/'evaluation-validation.json').read_text());assert v['status']=='passed' and v['self_distill_path']==('single' if c['arm']=='n-reader-joint-s42' else 'two_pass') and v.get('caption_count',v.get('captions'))==300
for f in v['files']:assert sha(f['path'])==f['sha256']
processor=json.loads((W/'processor-validation.json').read_text());assert processor['status']=='passed' and processor['original_parameters_equal'] is True
c['dependencies']={str(p):sha(p) for p in [W/'completion.json',W/'evaluation-validation.json',W/'processor-validation.json',W.parent/'submission.json']}
cp=S/'configs'/(stem+'.json');mp=S/'manifests'/(stem+'.yaml');assert not cp.exists() and not mp.exists()
for p,v in [(cp,c),(mp,m)]:
 p.parent.mkdir(exist_ok=True)
 with p.open('x') as out:json.dump(v,out,indent=2,sort_keys=True);out.write('\n')
sys.dont_write_bytecode=True;sys.path.insert(0,str(S));from submit import validate
validate(cp)
print(json.dumps(dict(status='fresh-validated-not-submitted',arm=c['arm'],files=[dict(name=str(p.relative_to(S)),sha256=sha(p),bytes=p.stat().st_size,data=base64.b64encode(p.read_bytes()).decode()) for p in [cp,mp]])))
'''
with (D/('prepare-final-judge-a15-'+label+'.invoked')).open('x') as f:f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
cmd="python3 -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(src.encode()).decode()+"\"))'"
r=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','63662',cmd],input=json.dumps(dict(config=c,manifest=m,setup=str(S),stem=stem)),capture_output=True,text=True,timeout=180)
assert r.returncode==0,'preparation incomplete; reconcile without replay'
x=json.loads(r.stdout)
for f in x['files']:
 b=base64.b64decode(f.pop('data'));assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256'];p=J/f['name'];p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as out:out.write(b)
(D/('final-judge-a15-'+label+'-config.json')).write_text(json.dumps(x,indent=2)+'\n');print(json.dumps({k:v for k,v in x.items() if k!='files'}))
