"""Bind one approved CPU checkpoint-return job after a formal arm completes."""
import base64, datetime, hashlib, json, subprocess, sys
from pathlib import Path

D=Path(__file__).parent; arm=sys.argv[1]; assert arm in ['n-twopass-rsep','n-reader-joint','n-none-twopass']
P=D/'checkpoint-return-a10'; attempt='a05'; Q=D/'formal-training-a05'; PE=D/'posteval-a20'; A=D/'pr-102'
dep=json.loads((D/'deployment-return-a10.json').read_text()); S=Path(dep['setup'])
base=json.loads((Q/'configs'/('train-'+arm+'-'+attempt+'.json')).read_text()); W=Path(base['control'])/'worker'
stem='return-'+arm+'-a10'
c=dict(head=base['head'],kind='checkpoint-return',experiment=base['experiment'],approval_id=6718977979,
       arm=arm,run_name=arm+'-s42',runner='seed',optimizer=False,steps=[1000,2500,5000,10000,22667],
       gpus=0,cpus=4,memory_mib=64000,timeout_seconds=43200,root=base['root'],repo=base['repo'],
       control=str(S/'jobs'/stem),formal_completion=str(W/'completion.json'),training_complete=str(W/'training-complete.json'),
       sources={f['name']:f['sha256'] for f in dep['files']},code_sources=dict(base['code_sources']),checkpoints=[])
for name in ['devtools/checkpoint_return.py','devtools/fetch_azure_assets.py','devtools/api_errors.py','experiments/'+base['experiment']+'/README.md']:
    c['code_sources'][name]=hashlib.sha256(subprocess.check_output(['git','show',base['head']+':'+name],cwd=A)).hexdigest()
files=[]
for step in c['steps']:
    profile='final' if step==22667 else 'milestone'
    ec=json.loads((PE/'configs'/('eval-'+arm+'-'+profile+'-'+str(step)+'-a20.json')).read_text())
    assert ec['arm']==arm and ec['step']==step
    raw=(PE/ec['checkpoint_manifest']).read_bytes(); digest=hashlib.sha256(raw).hexdigest()
    assert digest==ec['checkpoint_manifest_sha256']
    name='inputs/'+arm+'-'+str(step)+'.json'
    c['checkpoints'].append(dict(step=step,manifest=name,manifest_sha256=digest))
    files.append(dict(name=name,bytes=len(raw),sha256=digest,data=base64.b64encode(raw).decode()))
m=json.loads((Q/'manifests'/('train-'+arm+'-'+attempt+'.yaml')).read_text())
m['caption']=m['jobDefVersion']['name']='s66_return_'+{'n-twopass-rsep':'psep','n-reader-joint':'rjoint','n-none-twopass':'pnone'}[arm]
role=m['jobDefVersion']['resource']['arnoldConfig']['roles'][0];role.update(gpu=0,cpu=4,memory=64000);role.pop('gpuv',None)
m['jobRunParams']['entrypointFullScript']='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 43200s /usr/bin/python3 '+str(S/'worker.py')+' '+str(S/'configs'/(stem+'.json'))+'\n'
src=r'''
import base64,hashlib,json,sys
from pathlib import Path
x=json.loads(sys.stdin.read());c=x['config'];S=Path(x['setup']);W=Path(c['formal_completion']).parent;stem=x['stem'];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
d=json.loads((W/'completion.json').read_text());t=json.loads((W/'training-complete.json').read_text())
assert d['status']==t['status']=='passed' and d['exit_code']==0 and t['global_step']==22667 and t['arm']==c['arm']
c['dependencies']={str(p):sha(p) for p in [W/'completion.json',W/'training-complete.json',W/'checkpoint-inventory.json',W/(c['arm']+'-training-verification.json'),W/('train-'+c['arm']+'-post-warmup-gate.json')]}
files=x['files']
for name,value in [('configs/'+stem+'.json',c),('manifests/'+stem+'.yaml',x['manifest'])]:
 b=(json.dumps(value,indent=2,sort_keys=True)+'\n').encode();files.append(dict(name=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
assert all(not (S/f['name']).exists() for f in files)
for f in files:
 b=base64.b64decode(f['data']);assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256'];p=S/f['name'];p.parent.mkdir(exist_ok=True)
 with p.open('xb') as out:out.write(b)
sys.dont_write_bytecode=True;sys.path.insert(0,str(S));from submit import validate
validate(S/'configs'/(stem+'.json'));print(json.dumps(dict(status='fresh-validated-not-submitted',arm=c['arm'],files=files)))
'''
with (D/('prepare-return-a10-'+arm+'.invoked')).open('x') as f:f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
cmd="python3 -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(src.encode()).decode()+"\"))'"
r=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','63662',cmd],input=json.dumps(dict(config=c,manifest=m,setup=str(S),stem=stem,files=files)),capture_output=True,text=True,timeout=240)
assert r.returncode==0,'preparation incomplete; reconcile without replay'
x=json.loads(r.stdout)
for f in x['files']:
 b=base64.b64decode(f.pop('data'));assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256'];p=P/f['name'];p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as out:out.write(b)
(D/('return-a10-'+arm+'-config.json')).write_text(json.dumps(x,indent=2)+'\n');print(json.dumps({k:v for k,v in x.items() if k!='files'}))
