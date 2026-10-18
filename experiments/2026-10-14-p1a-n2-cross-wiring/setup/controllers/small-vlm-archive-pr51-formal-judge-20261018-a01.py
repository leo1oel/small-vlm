from pathlib import Path
import json,base64,gzip,hashlib,subprocess,datetime,ast
E=Path('/Users/bytedance/Desktop/code/pr-51/experiments/2026-10-14-p1a-n2-cross-wiring');D=E/'setup/evidence/formal-judge-complete-20261018-a01';R=Path('/tmp/small-vlm-pr51-retained-formal-judge-20261018-a01');assert not D.exists() and not R.exists()
obs=json.loads(Path('/tmp/small-vlm-pr51-formal-judges-observation-20261018T102345Z.json').read_text());pins={r['name']:{'job_id':r['job_id'],'completion_sha256':r['public']['completion.json']['sha256']} for r in obs['rows']};assert len(pins)==4

code=r'''
from pathlib import Path
import json,base64,gzip,hashlib,math,subprocess
B=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai');ROOT=B/'small-vlm-seed';ID='2026-10-14-p1a-n2-cross-wiring';C=ROOT/'setup'/ID/'a01';PINS=PAYLOAD;files={};verified={}
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text())
def finite(v):
 if isinstance(v,float):assert math.isfinite(v)
 elif isinstance(v,dict):
  for x in v.values():finite(x)
 elif isinstance(v,list):
  for x in v:finite(x)
def take(p,rel,packed):
 assert '.private.' not in str(p) and not p.is_symlink();b=p.read_bytes();s=gzip.compress(b,mtime=0) if packed else b;files[rel]={'source':str(p),'bytes':len(b),'sha256':sha(b),'stored_bytes':len(s),'stored_sha256':sha(s),'gzip':packed,'base64':base64.b64encode(s).decode()}
for name,pin in PINS.items():
 source=B/'small-vlm-launch-pr51-formal-judge-20261018-a01';g=['git','-C',str(source)];assert subprocess.check_output(g+['rev-parse','HEAD'],text=True).strip()=='0f1a09fc57515f754279a09b8583c5340467aa02';assert not subprocess.check_output(g+['status','--porcelain','--untracked-files=all'],text=True).strip();subprocess.run(g+['diff','--exit-code','--quiet','579e71c75ebfce3601e2cf2353458844e201b165','--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md',':!devtools/eval_capeval_judge.py',':!tests/test_capeval_judge_retry.py'],check=True)
 for fn,expected in {'devtools/eval_capeval_judge.py':'072ec51291c08d4555734bbaba1ab82eea7fc9543cb10e758d479c123e6e56f7','tests/test_capeval_judge_retry.py':'aab90d3b46695659b83c003d976391caa9e2c034fbce55ce10874eeb6f5d20af'}.items():assert sha((source/fn).read_bytes())==expected
 w=C/'formal-judge-20261018-a01'/(name+'-formal-judge-20261018-a01')/'worker';assert sha((w/'completion.json').read_bytes())==pin['completion_sha256'];c=read(w/'completion.json');assert c['job_id']==pin['job_id'] and c['status']=='passed' and c['phase']=='completed' and c['exit_code']==c['child_exit_code']==0
 for n,h in c['artifact_sha256'].items():assert Path(n).name==n and '.private.' not in n and sha((w/n).read_bytes())==h;take(w/n,name+'/worker/'+n,False)
 take(w/'completion.json',name+'/worker/completion.json',False);o=read(w/'outputs.json');assert o['status']=='passed' and set(o['passes'])=={'1','2','3'};d=Path(o['output']);assert d==ROOT/'runs'/ID/'eval'/name/'judge';images=None
 for i,row in o['passes'].items():
  pd=d/('pass-'+i);assert row['images']==300 and row['checklist_items']==14965;m=read(pd/'judge_metadata.json');assert m['num_images']==300 and m['num_checklist_items']==14965 and m['workers']==8
  rows=[json.loads(l) for l in (pd/'evaluate.jsonl').read_text().splitlines() if l.strip()];assert len(rows)==300 and len({r['image_id'] for r in rows})==300 and sum(r['total1'] for r in rows)==14965;assert all(r['status']=='ok' and r['model_id']==ID+'-'+name for r in rows);current=sorted(r['image_id'] for r in rows)
  if images is None:images=current
  else:assert images==current
  finite(rows);finite(read(pd/'metrics.json'));finite(read(pd/'results_summary.json'))
  verdicts=[json.loads(l) for l in (pd/'verdicts.jsonl').read_text().splitlines() if l.strip()];assert {r['image_id']:(r['yes1'],r['no1'],r['total1'],r['status']) for r in verdicts}=={r['image_id']:(r['yes1'],r['no1'],r['total1'],r['status']) for r in rows}
  for n,v in row['files'].items():
   assert Path(n).name==n and Path(n).suffix in ('.json','.jsonl') and '.private.' not in n;p=pd/n;assert p.stat().st_size==v['bytes'] and sha(p.read_bytes())==v['sha256'];take(p,name+'/pass-'+i+'/'+n+'.gz',True)
 verified[name]={'job_id':pin['job_id'],'completion_sha256':pin['completion_sha256'],'completion':c,'outputs':o,'three_passes_exact_images_items_models_status_and_finite':'passed','source_core_clean':'passed'}
print(json.dumps({'files':files,'verified':verified}))
'''.replace('PAYLOAD',repr(pins));ast.parse(code)
r=subprocess.run(['ssh','63662','python3 -'],input=code,text=True,capture_output=True,timeout=300);assert r.returncode==0,r.stderr[-2000:];v=json.loads(r.stdout);D.mkdir(parents=True);R.mkdir();retained={};public={}
for rel,m in v['files'].items():
 b=base64.b64decode(m.pop('base64'));assert len(b)==m['stored_bytes'] and hashlib.sha256(b).hexdigest()==m['stored_sha256'];raw=gzip.decompress(b) if m['gzip'] else b;assert len(raw)==m['bytes'] and hashlib.sha256(raw).hexdigest()==m['sha256'];p=(R if m['gzip'] else D)/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b);m['local_copy']=str(p);(retained if m['gzip'] else public)[rel]=m
(D/'retained-originals.json').write_text(json.dumps({'status':'passed','files':retained,'NAS_originals_retained':True,'private_logs_read':False,'judge_retries':0},indent=2)+'\n');(D/'transfer-and-validation.json').write_text(json.dumps({'status':'passed','at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'public_files':public,'verified':v['verified']},indent=2)+'\n');print(json.dumps({'status':'passed','public_files':len(public),'retained_files':len(retained),'original_bytes':sum(m['bytes'] for m in retained.values()),'retained_bytes':sum(m['stored_bytes'] for m in retained.values())}))
