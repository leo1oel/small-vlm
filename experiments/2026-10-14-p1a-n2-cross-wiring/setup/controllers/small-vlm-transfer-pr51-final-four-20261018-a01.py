import base64,datetime,gzip,hashlib,json,subprocess
from pathlib import Path
ID='2026-10-14-p1a-n2-cross-wiring';T=Path('/Users/bytedance/Desktop/code/pr-51');E=T/'experiments'/ID;D=E/'setup/evidence/final-four-complete-20261018-a01';sha=lambda b:hashlib.sha256(b).hexdigest()
code=r'''
import base64,hashlib,json
from pathlib import Path
D=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/2026-10-14-p1a-n2-cross-wiring/a01/final-four-closeout-20261018-a01');sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((D/'completion.json').read_bytes())=='5cb9988929c73503ab1d8a17ef8cd35aa5d825d8681f904b5caa101359f0a5e2'
c=json.loads((D/'completion.json').read_text());assert c['status']=='passed' and c['runs']==4
out=[]
def pack(p,rel,h=None):
 assert p.is_file() and not p.is_symlink() and '.private.' not in str(p)
 b=p.read_bytes();v=sha(b)
 if h:assert v==h
 out.append({'source':str(p),'relative':rel,'bytes':len(b),'sha256':v,'base64':base64.b64encode(b).decode()})
for p in [D/'invoked.json',D/'completion.json']+sorted(D.glob('*-completed.json')):
 pack(p,'setup/evidence/final-four-complete-20261018-a01/'+p.name)
 if p.name.endswith('-completed.json'):
  r=json.loads(p.read_text());assert r['status']=='passed'
  for n,m in r['files'].items():
   q=Path(n);assert q.parts[:2]==('experiments','2026-10-14-p1a-n2-cross-wiring') and '..' not in q.parts
   pack(Path(r['result_repo'])/q,str(Path(*q.parts[2:])),m['sha256']);assert out[-1]['bytes']==m['bytes']
print(json.dumps(out))
'''
r=subprocess.run(['ssh','63662','python3','-'],input=code,text=True,capture_output=True,timeout=180);assert r.returncode==0,r.stderr[-1200:];fs=json.loads(r.stdout);data={}
for f in fs:
 b=base64.b64decode(f.pop('base64'));assert len(b)==f['bytes'] and sha(b)==f['sha256'];data[f['relative']]=b
for rel,b in data.items():
 if rel.endswith('/collected.json'):
  c=json.loads(b)
  for n,m in c['files'].items():
   v=data[str(Path(rel).parent/n)];raw=gzip.decompress(v) if n.endswith('.gz') else v
   assert len(raw)==m['bytes'] and sha(raw)==m['sha256']
for rel,b in data.items():
 p=E/rel;assert not p.exists(),str(p)
total=sum(p.stat().st_size for p in E.rglob('*') if p.is_file())+sum(len(b) for b in data.values());assert total<26214400,(total,26214400)
for rel,b in data.items():
 p=E/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b);assert sha(p.read_bytes())==sha(b)
v={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed','files':fs,'file_count':len(fs),'stored_bytes':sum(len(b) for b in data.values()),'collect_original_hashes_verified':True,'experiment_stored_bytes_before_index':total,'private_reads':0,'native_queries':0,'gpu_calls':0,'judge_calls':0}
(D/'transfer-and-validation.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps({k:v for k,v in v.items() if k!='files'}))
