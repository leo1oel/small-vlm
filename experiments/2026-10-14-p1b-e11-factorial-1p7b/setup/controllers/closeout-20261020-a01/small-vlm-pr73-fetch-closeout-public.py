from pathlib import Path
import subprocess,json,base64,hashlib,sys,datetime
REPO=Path('/Users/bytedance/Desktop/code/pr-73');ID='2026-10-14-p1b-e11-factorial-1p7b';EVID=REPO/'experiments'/ID/'setup/evidence/closeout-20261020-a01';mode=sys.argv[1];assert mode in ['wandb','returns','return-launch']
code='''import pathlib,json,base64,hashlib
root=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/2026-10-14-p1b-e11-factorial-1p7b/closeout-20261020-a01')
mode=%r
if mode=='wandb':
 paths=list((root/'wandb-backfill').glob('*.json'))+[root/'wandb-backfill/progress.jsonl',root/'wandb-backfill.py',root/'wandb-backfill-launch.json']
elif mode=='return-launch':
 paths=[root/'return-worker.py',root/'launch.json']
 for arm in ['n-none','n-dist','x-none','x-dist','x-sig']:
  paths += [root/('return-'+arm)/n for n in ['invoked.json','input-inventory.json']]
else:
 paths=[root/'return-worker.py',root/'launch.json']
 for arm in ['n-none','n-dist','x-none','x-dist','x-sig']:
  d=root/('return-'+arm);c=json.loads((d/'completion.json').read_text());assert c['status']=='passed' and c['exit_code']==0
  paths+=list(d.glob('*.json'))+[d/'progress.jsonl']
  paths+=[pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-results-pr73-closeout-a01/experiments/2026-10-14-p1b-e11-factorial-1p7b/results')/(arm+'-s42')/'checkpoints.json']
for p in paths:
 assert '.private.' not in str(p) and p.is_file()
 b=p.read_bytes();print(json.dumps({'source':str(p),'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'b64':base64.b64encode(b).decode()}),flush=True)
'''%mode
r=subprocess.run(['ssh','63662','python3','-'],input=code,text=True,capture_output=True,timeout=55);assert r.returncode==0,r.stderr
records=[]
for line in r.stdout.splitlines():
 x=json.loads(line);b=base64.b64decode(x.pop('b64'));assert len(b)==x['bytes'] and hashlib.sha256(b).hexdigest()==x['sha256'];source=x['source']
 if '/results/' in source:
  rel=source.split('/results/',1)[1];dest=REPO/'experiments'/ID/'results'/rel
 else:
  rel=source.split('/closeout-20261020-a01/',1)[1];dest=EVID/rel
 dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():assert dest.read_bytes()==b
 else:dest.write_bytes(b)
 records.append({**x,'destination':str(dest.relative_to(REPO))})
(EVID/(mode+'-transfer-and-validation.json')).write_text(json.dumps({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed','files':records},indent=2)+'\n');print(json.dumps({'status':'passed','mode':mode,'files':len(records),'bytes':sum(x['bytes'] for x in records)}))
