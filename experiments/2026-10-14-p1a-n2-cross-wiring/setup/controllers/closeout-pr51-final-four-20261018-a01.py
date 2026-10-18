"""Once-only original summaries and collection for four verified N2 final runs. Zero API/GPU calls."""
import datetime,gzip,hashlib,json,math,os,shutil,subprocess,sys
from pathlib import Path
B=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai');ROOT=B/'small-vlm-seed';ID='2026-10-14-p1a-n2-cross-wiring';CORE='579e71c75ebfce3601e2cf2353458844e201b165';HEAD='0f1a09fc57515f754279a09b8583c5340467aa02'
SOURCE=B/'small-vlm-launch-pr51-formal-judge-20261018-a01';OUT=ROOT/'setup'/ID/'a01/final-four-closeout-20261018-a01';DEST=B/'small-vlm-results-pr51-final-four-20261018-a01';PLAN=Path('/tmp/small-vlm-pr51-final-four-inputs-20261018-a01.json')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def stop():assert not any(p.exists() for p in (ROOT/'setup/STOP',OUT.parent.parent/'STOP',OUT.parent/'STOP',OUT/'STOP'))
def freeze():
 g=['git','-C',str(SOURCE)];assert subprocess.check_output(g+['rev-parse','HEAD'],text=True).strip()==HEAD;assert not subprocess.check_output(g+['status','--porcelain','--untracked-files=all'],text=True).strip()
 subprocess.run(g+['diff','--quiet','--exit-code',CORE,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md',':!devtools/eval_capeval_judge.py',':!tests/test_capeval_judge_retry.py'],check=True)
 for n,h in {'devtools/eval_capeval_judge.py':'072ec51291c08d4555734bbaba1ab82eea7fc9543cb10e758d479c123e6e56f7','tests/test_capeval_judge_retry.py':'aab90d3b46695659b83c003d976391caa9e2c034fbce55ce10874eeb6f5d20af'}.items():assert sha(SOURCE/n)==h
def finite(v):
 if isinstance(v,float):assert math.isfinite(v)
 elif isinstance(v,dict):
  for a in v.values():finite(a)
 elif isinstance(v,list):
  for a in v:finite(a)
def validate():
 stop();freeze();assert sha(PLAN)=='2f16af261110647881117e0bb844176090b32f30c2d9bdb684314a09186cb8d4';assert not OUT.exists() and not DEST.exists();plans=read(PLAN);assert len(plans)==4 and {q['name'] for q in plans}=={'n2a-s42','n2a-s43','n2b-s42','n2b-s43'}
 for q in plans:
  for r in q['parents']:
   assert '.private.' not in r['source'] and sha(r['source'])==r['sha256'];c=read(r['source']);assert c['status']=='passed' and c['phase']=='completed' and c['exit_code']==c['child_exit_code']==0
  for f in q['files']:
   p=Path(f['source']);assert '.private.' not in str(p) and p.is_file() and not p.is_symlink() and p.stat().st_size==f['bytes'] and sha(p)==f['sha256'];assert not Path(f['relative']).is_absolute() and '..' not in Path(f['relative']).parts
 return plans
def main():
 os.umask(0o077);plans=validate();OUT.mkdir();DEST.mkdir();write(OUT/'invoked.json',{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'controller_sha256':sha(__file__),'input_plan_sha256':sha(PLAN),'runs':[q['name'] for q in plans],'gpu_calls':0,'judge_calls':0});phase='copy';name=None
 sys.path.insert(0,str(SOURCE/'devtools'));import experiments
 try:
  for q in plans:
   stop();name=q['name'];d=DEST/'inputs'/name;d.mkdir(parents=True);phase='copy'
   for f in q['files']:
    p=d/f['relative'];p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f['source'],p);assert sha(p)==f['sha256']
   assert len(read(d/'capeval-captions.json'))==300
   for i in (1,2,3):
    m=read(d/f'judge/pass-{i}/judge_metadata.json');assert m['num_images']==300 and m['num_checklist_items']==14965 and m['workers']==8
    rows=[json.loads(l) for l in (d/f'judge/pass-{i}/evaluate.jsonl').read_text().splitlines() if l.strip()];assert len(rows)==len({r['image_id'] for r in rows})==300 and sum(r['total1'] for r in rows)==14965 and all(r['status']=='ok' and r['model_id']==ID+'-'+name for r in rows);finite(rows)
   phase='summary'
   with (OUT/(name+'-summary.private.log')).open('x') as log:
    r=subprocess.run([sys.executable,str(SOURCE/'devtools/eval_stats.py'),'summarize',str(d)],cwd=SOURCE,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},stdout=log,stderr=subprocess.STDOUT,timeout=600)
   assert r.returncode==0;summary=read(d/'tier_a.json');assert set(summary['measurements'])=={'coco1000','recap256','capeval'} and summary['capeval']['n_images']==300 and summary['capeval']['n_passes']==3;finite(summary)
   phase='collect';repo=DEST/'collected'/name;(repo/'experiments'/ID).mkdir(parents=True);shutil.copyfile(SOURCE/'experiments'/ID/'README.md',repo/'experiments'/ID/'README.md');paths=experiments.collect(repo,ID,name,d)
   files={p:{'bytes':(repo/p).stat().st_size,'sha256':sha(repo/p)} for p in paths};write(OUT/(name+'-completed.json'),{'status':'passed','summary_sha256':sha(d/'tier_a.json'),'input_dir':str(d),'result_repo':str(repo),'files':files})
  freeze();write(OUT/'completion.json',{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed','exit_code':0,'phase':'completed','runs':4,'gpu_calls':0,'judge_calls':0})
 except BaseException as e:
  write(OUT/'completion.json',{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'failed','phase':phase,'name':name,'error_class':type(e).__name__});raise
if __name__=='__main__':
 if sys.argv[1:]==['--validate']:validate();print(json.dumps({'status':'passed','mode':'readonly_unconsumed'}))
 else:main()
