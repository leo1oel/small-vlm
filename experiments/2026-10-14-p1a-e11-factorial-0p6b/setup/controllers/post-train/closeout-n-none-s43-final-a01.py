"""Once-only original final summary/collect after three successful judge passes; no API/GPU calls."""
import datetime,hashlib,json,math,os,shutil,subprocess,sys,time,gzip
from pathlib import Path
B=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai');ROOT=B/'small-vlm-seed';ID='2026-10-14-p1a-e11-factorial-0p6b';C=ROOT/'setup'/ID/'a03'
NAME='n-none-s43';PINS={'judge': {'job_id': 'f3b52bc1e17502a6', 'completion_sha256': '6c0ac5acb72a5b5d95cfcecf3952242193aef2f2b8d0ebc507b09658d8333269'}, 'scores': {'job_id': '76603fbc1af848b6', 'completion_sha256': '7f7cee7263b58dca59c9ce59ed54319901f80dca415cf6455fe1f0c7a8927dec'}, 'captions': {'job_id': 'dfcd6e1f6e7adbac', 'completion_sha256': 'b5f9412f33900c7136428163ecf35e3bd482288630ca7e7677837bd570d2ff32'}};HEAD='7e82e6b9ea4011c9ac00497128ce3fc46a72a746';CORE='0b42da3877cccc7e6d3770793d2fc101b8dbf217'
SOURCE=B/('small-vlm-launch-pr50-judge-'+NAME+'-a01');OUT=C/('closeout-'+NAME+'-final-a01');DEST=B/('small-vlm-results-pr50-'+NAME+'-final-a01');D=ROOT/'runs'/ID/'eval'/NAME
SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def finite(v):
 if isinstance(v,float):assert math.isfinite(v)
 elif isinstance(v,dict):
  for x in v.values():finite(x)
 elif isinstance(v,list):
  for x in v:finite(x)
def stop():assert not any(p.exists() for p in (ROOT/'setup/STOP',C.parent/'STOP',C/'STOP',OUT/'STOP',C/'tier-a-a01/STOP'))
def freeze():
 g=['git','-C',str(SOURCE)];assert subprocess.check_output(g+['rev-parse','HEAD'],text=True,timeout=60).strip()==HEAD;assert not subprocess.check_output(g+['status','--porcelain','--untracked-files=all'],text=True,timeout=60).strip();subprocess.run(g+['diff','--exit-code','--quiet',CORE,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md'],check=True,timeout=60)
def validate():
 stop();freeze();assert not OUT.exists() and not DEST.exists() and not (D/'tier_a.json').exists();v={}
 for part,pin in PINS.items():
  w=C/'judge-a01'/(NAME+'-judge-a01')/'worker' if part=='judge' else C/'tier-a-a01'/(NAME+'-22667-'+part+'-a01')/'worker';assert SHA(w/'completion.json')==pin['completion_sha256'];c=read(w/'completion.json');assert c['job_id']==pin['job_id'] and c['status']=='passed' and c['phase']=='completed' and c['exit_code']==c['child_exit_code']==0
  s=read(w.parent/'submission.json');assert s['job_id']==pin['job_id'] and s['approved_core']==CORE
  if part=='judge':assert s['launch_commit']==HEAD
  for n,h in c['artifact_sha256'].items():assert Path(n).name==n and '.private.' not in n and SHA(w/n)==h
  o=read(w/'outputs.json');assert o['status']=='passed';v[part]={'completion_sha256':pin['completion_sha256'],'job_id':pin['job_id'],'outputs':o}
  if part!='judge':
   assert Path(o['output'])==D
   for n,m in o['files'].items():assert Path(n).name==n and '.private.' not in n and SHA(D/n)==m['sha256'] and (D/n).stat().st_size==m['bytes']
  else:
   assert Path(o['output'])==D/'judge' and set(o['passes'])=={'1','2','3'};images=None
   for i,row in o['passes'].items():
    pd=D/'judge'/('pass-'+i);m=read(pd/'judge_metadata.json');assert m['num_images']==300 and m['num_checklist_items']==14965 and m['workers']==8
    for n,m in row['files'].items():assert Path(n).name==n and '.private.' not in n and SHA(pd/n)==m['sha256'] and (pd/n).stat().st_size==m['bytes']
    rows=[json.loads(l) for l in (pd/'evaluate.jsonl').read_text().splitlines() if l.strip()];assert len(rows)==300 and len({r['image_id'] for r in rows})==300 and sum(r['total1'] for r in rows)==14965;assert all(r['status']=='ok' and r['model_id']==ID+'-'+NAME for r in rows);current=sorted(r['image_id'] for r in rows)
    if images is None:images=current
    else:assert images==current
    finite(rows);finite(read(pd/'metrics.json'));finite(read(pd/'results_summary.json'))
 coco=read(D/'coco1000.json');recap=[json.loads(l) for l in (D/'recap256.jsonl').read_text().splitlines() if l.strip()];caps=read(D/'capeval-captions.json');assert len(coco['rows'])==1000 and len(recap)==256 and isinstance(caps,dict) and len(caps)==300 and all(isinstance(x,str) and x.strip() for x in caps.values());finite(coco);finite(recap)
 sys.path.insert(0,str(SOURCE/'devtools'));sys.dont_write_bytecode=True;import experiments
 sizes=[]
 for p in experiments.result_files(D):
  assert '.private.' not in str(p);b=p.read_bytes();b=gzip.compress(b,mtime=0) if len(b)>experiments.GZIP_OVER else b;assert len(b)<=experiments.MAX_FILE_BYTES;sizes.append(len(b))
 assert sum(sizes)+1000000<experiments.MAX_EXPERIMENT_BYTES
 v['collect_preflight']={'files':len(sizes),'stored_bytes_without_summary_manifest_readme':sum(sizes)};return v

def main():
 os.umask(0o077);v=validate();OUT.mkdir();write(OUT/'invoked.json',{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'controller_sha256':SHA(Path(__file__)),'source':str(SOURCE),'head':HEAD,'gpu_reruns':0,'judge_calls':0});write(OUT/'verification.json',{'status':'passed','validation':v});phase='prepare'
 try:
  (DEST/'experiments'/ID).mkdir(parents=True);shutil.copyfile(SOURCE/'experiments'/ID/'README.md',DEST/'experiments'/ID/'README.md');import experiments
  stop();phase='summary';beg=time.time()
  with (OUT/'summary.private.log').open('x') as log:r=subprocess.run(['/tmp/small-vlm-seed-runtime/venvs/small-vlm/bin/python',str(SOURCE/'devtools/eval_stats.py'),'summarize',str(D)],cwd=SOURCE,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(SOURCE/'src')+':'+str(SOURCE/'devtools')},stdout=log,stderr=subprocess.STDOUT,timeout=600)
  assert r.returncode==0;summary=read(D/'tier_a.json');assert set(summary['measurements'])=={'coco1000','recap256','capeval'};cap=summary['capeval'];assert cap['n_images']==300 and cap['n_passes']==3;finite(summary);write(OUT/'summary.completed.json',{'exit_code':0,'seconds':time.time()-beg,'summary_sha256':SHA(D/'tier_a.json')})
  phase='collect';stop();assert all('.private.' not in str(p) for p in experiments.result_files(D));paths=experiments.collect(DEST,ID,NAME,D);write(OUT/'collect.completed.json',{'status':'passed','original_collect':str(SOURCE/'devtools/experiments.py'),'files':{p:{'bytes':(DEST/p).stat().st_size,'sha256':SHA(DEST/p)} for p in paths}});freeze();write(OUT/'completion.json',{'status':'passed','exit_code':0,'phase':'completed','at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'verification_sha256':SHA(OUT/'verification.json'),'gpu_reruns':0,'judge_calls':0})
 except BaseException as e:write(OUT/'completion.json',{'status':'failed','phase':phase,'error_class':type(e).__name__});raise
if __name__=='__main__':
 if sys.argv[1:]==['--validate']:print(json.dumps({'status':'passed','validation':validate()}))
 else:main()
