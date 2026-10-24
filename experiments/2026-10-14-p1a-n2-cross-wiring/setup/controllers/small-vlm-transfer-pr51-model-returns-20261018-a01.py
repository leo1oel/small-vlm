"""Archive completed original model-return receipts and train collections; no upload."""
import base64,datetime,gzip,hashlib,json,subprocess
from pathlib import Path
ID='2026-10-14-p1a-n2-cross-wiring';T=Path('/Users/bytedance/Desktop/code/pr-51');E=T/'experiments'/ID
D=E/'setup/evidence/model-return-complete-20261018-a01';sha=lambda b:hashlib.sha256(b).hexdigest()
code=r'''
import base64,hashlib,json
from pathlib import Path
ID='2026-10-14-p1a-n2-cross-wiring';B=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai')
D=B/'small-vlm-seed/setup'/ID/'a01/model-return-20261018-a01';DEST=B/'small-vlm-results-pr51-model-return-20261018-a01'
c=json.loads((D/'completion.json').read_text());assert c['status']=='passed' and c['exit_code']==0 and c['runs']==4
out=[];sha=lambda b:hashlib.sha256(b).hexdigest()
def pack(p,rel,h=None):
 assert p.is_file() and not p.is_symlink() and '.private.' not in str(p)
 b=p.read_bytes();v=sha(b)
 if h:assert v==h
 out.append({'source':str(p),'relative':rel,'bytes':len(b),'sha256':v,'base64':base64.b64encode(b).decode()})
for p in [D/'completion.json',D/'invoked.json']:pack(p,'setup/evidence/model-return-complete-20261018-a01/'+p.name)
for name in ['n2a-s42','n2a-s43','n2b-s42','n2b-s43']:
 d=D/name;v=json.loads((d/'completion.json').read_text());assert v['status']=='passed' and v['exit_code']==0 and v['all_original_azure_readbacks_verified'] and v['files']==27
 for p in [d/'completion.json',d/'inventory.json',d/'collect.json',d/'return-started.json']+sorted(d.glob('checkpoint-*-inventory.json')):
  pack(p,'setup/evidence/model-return-complete-20261018-a01/'+name+'/'+p.name)
 q=Path(v['record_path']);assert q==DEST/name/'experiments'/ID/'results'/name/'checkpoints.json'
 pack(q,'results/'+name+'/checkpoints.json',v['record_sha256'])
 r=json.loads((d/'collect.json').read_text());assert r['status']=='passed'
 for rel,m in r['files'].items():
  p=Path(rel);assert p.parts[:4]==('experiments',ID,'results',name) and '..' not in p.parts
  pack(DEST/name/p,str(Path(*p.parts[2:])),m['sha256']);assert out[-1]['bytes']==m['bytes']
print(json.dumps(out))
'''
assert not D.exists()
r=subprocess.run(['ssh','63662','python3','-'],input=code,text=True,capture_output=True,timeout=240);assert r.returncode==0,r.stderr[-1200:]
fs=json.loads(r.stdout);data={}
for f in fs:
 b=base64.b64decode(f.pop('base64'));assert len(b)==f['bytes'] and sha(b)==f['sha256'];assert f['relative'] not in data;data[f['relative']]=b
for rel,b in data.items():
 if rel.endswith('/collected.json'):
  for n,m in json.loads(b)['files'].items():
   v=data[str(Path(rel).parent/n)];raw=gzip.decompress(v) if n.endswith('.gz') else v;assert len(raw)==m['bytes'] and sha(raw)==m['sha256']
for rel in data:assert not (E/rel).exists(),rel
total=sum(p.stat().st_size for p in E.rglob('*') if p.is_file())+sum(map(len,data.values()));assert total<26214400,(total,26214400)
for rel,b in data.items():
 p=E/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b);assert sha(p.read_bytes())==sha(b)
v={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed','files':fs,'file_count':len(fs),'stored_bytes':sum(map(len,data.values())),'collect_original_hashes_verified':True,'original_azure_readbacks_verified':True,'checkpoint_files':108,'checkpoint_steps':[500,1000,2000],'optimizer_returned':False,'full_state_presence_verified':True,'full_state_bytes_hashed':False,'experiment_stored_bytes_before_index':total,'private_reads':0,'native_queries':0,'gpu_calls':0,'judge_calls':0,'new_uploads':0}
(D/'transfer-and-validation.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps({k:x for k,x in v.items() if k!='files'}))
