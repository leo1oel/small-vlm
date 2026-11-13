"""Prepare only the prescribed completed-arm evaluations for a completed arm; no scheduler calls."""
import base64,datetime,hashlib,json,subprocess,sys
from pathlib import Path
D=Path(__file__).parent;arm=sys.argv[1];assert arm in ['n-twopass-rsep','n-reader-joint','n-none-twopass'];P=D/'posteval-a20';attempt='a05';Q=D/'formal-training-a05'
base=json.loads((Q/'configs'/('train-'+arm+'-'+attempt+'.json')).read_text());dep=json.loads((D/'deployment-posteval-a20.json').read_text());S=Path(dep['setup']);W=Path(base['control'])/'worker'
c=dict(head=base['head'],kind='posttrain-eval',arm=arm,gpus=1,cpus=8,memory_mib=128000,seed=42,approval_id=6718977979,experiment=base['experiment'],root=base['root'],repo=base['repo'],formal_completion=str(W/'completion.json'),training_complete=str(W/'training-complete.json'),checkpoint_inventory=str(W/'checkpoint-inventory.json'),sources={f['name']:f['sha256'] for f in dep['files']},code_sources=base['code_sources'])
c['code_sources']['devtools/paper_heldout_eval.slurm']=hashlib.sha256(subprocess.check_output(['git','show',base['head']+':devtools/paper_heldout_eval.slurm'],cwd=D/'pr-102')).hexdigest()
m=json.loads((Q/'manifests'/('train-'+arm+'-'+attempt+'.yaml')).read_text());role=m['jobDefVersion']['resource']['arnoldConfig']['roles'][0];role.update(gpu=1,cpu=8,memory=128000)
src=r'''
import base64,hashlib,json,sys
from pathlib import Path
x=json.loads(sys.stdin.read());base=x['config'];S=Path(x['setup']);W=Path(base['formal_completion']).parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.dont_write_bytecode=True;sys.path.insert(0,str(S));from ranged_copy import stamp;from contract_eval import FILES,ID,shape;from submit import validate
completion=json.loads((W/'completion.json').read_text());assert completion['status']=='passed' and completion['exit_code']==0 and completion['head']==base['head']
trained=json.loads((W/'training-complete.json').read_text());assert trained['status']=='passed' and trained['global_step']==22667 and trained['arm']==base['arm']
grad=json.loads((W/('train-'+base['arm']+'-post-warmup-gate.json')).read_text());assert grad['status']=='passed' and grad['step']==880 and grad['window']==[681,880] and grad['median_window']==[700,880]
base['dependencies']={str(p):sha(p) for p in [W/'completion.json',W/'training-complete.json',W/'checkpoint-inventory.json',W/('train-'+base['arm']+'-post-warmup-gate.json'),W/(base['arm']+'-training-verification.json'),W.parent/'submission.json']}
files=[];manifests={}
for step in [1000,2500,5000,10000,22667]:
 source=Path(base['root'])/'runs'/ID/base['arm']/'0.6b/s42/cosine'/('checkpoint-'+str(step));done=json.loads((source/'checkpoint_complete.json').read_text());assert done['global_step']==step and done['world_size']==4
 records=[]
 for name in sorted(FILES):
  p=source/name;assert p.is_file() and not p.is_symlink();row=dict(name=name,bytes=p.stat().st_size,identity=stamp(p)[1:]);
  if name in ('processor_config.json','preprocessor_config.json'):row['sha256']=sha(p)
  records.append(row)
 name='inputs/'+base['arm']+'-'+str(step)+'.json';body=(json.dumps(dict(checkpoint=str(source),files=records),indent=2,sort_keys=True)+'\n').encode();manifests[step]=(name,hashlib.sha256(body).hexdigest());files.append((name,body))
for profile,steps in [('final',[22667]),('milestone',[1000,2500,5000,10000]),('single-diagnostic',[22667])]:
 if base['arm']=='n-reader-joint' and profile=='single-diagnostic':continue
 for step in steps:
  c=dict(base);stem='eval-'+c['arm']+'-'+profile+'-'+str(step)+'-a20';path='single' if profile=='single-diagnostic' or c['arm']=='n-reader-joint' else 'two_pass';suffix='-single' if profile=='single-diagnostic' else '-twopass' if path=='two_pass' else '';label=c['arm']+'-s42'+suffix+('-'+str(step) if profile=='milestone' else '')
  c.update(profile=profile,step=step,self_distill_path=path,parts={'final':['scores','captions'],'milestone':['milestone'],'single-diagnostic':[]}[profile],timeout_seconds=36000 if profile=='final' else 18000,eval_dir=str(Path(c['root'])/'runs'/ID/'eval'/label),control=str(S/'jobs'/stem),checkpoint_manifest=manifests[step][0],checkpoint_manifest_sha256=manifests[step][1]);shape(c)
  m=json.loads(json.dumps(x['manifest']));caption='s66_'+{'n-twopass-rsep':'psep','n-reader-joint':'rjoint','n-none-twopass':'pnone'}[c['arm']]+'_'+profile[:5]+'_'+str(step);m['caption']=m['jobDefVersion']['name']=caption;m['jobRunParams']['entrypointFullScript']='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s '+str(c['timeout_seconds'])+'s /usr/bin/python3 '+str(S/'worker.py')+' '+str(S/'configs'/(stem+'.json'))+'\n'
  for name,value in [('configs/'+stem+'.json',c),('manifests/'+stem+'.yaml',m)]:files.append((name,(json.dumps(value,indent=2,sort_keys=True)+'\n').encode()))
assert all(not (S/n).exists() for n,b in files)
for n,b in files:
 p=S/n;p.parent.mkdir(exist_ok=True)
 with p.open('xb') as out:out.write(b)
for n,b in files:
 if n.startswith('configs/'):validate(S/n)
print(json.dumps(dict(status='fresh-validated-not-submitted',arm=base['arm'],jobs=5 if base['arm']=='n-reader-joint' else 6,files=[dict(name=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()) for n,b in files])))
'''
with (D/('prepare-posteval-a20-'+arm+'.invoked')).open('x') as f:f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
cmd="python3 -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(src.encode()).decode()+"\"))'"
r=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','63662',cmd],input=json.dumps(dict(config=c,manifest=m,setup=str(S))),capture_output=True,text=True,timeout=240)
assert r.returncode==0,'preparation incomplete; reconcile without replay'
x=json.loads(r.stdout)
for f in x['files']:
 b=base64.b64decode(f.pop('data'));assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256'];p=P/f['name'];p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as out:out.write(b)
(D/('posteval-a20-'+arm+'-configs.json')).write_text(json.dumps(x,indent=2)+'\n');print(json.dumps({k:v for k,v in x.items() if k!='files'}))
