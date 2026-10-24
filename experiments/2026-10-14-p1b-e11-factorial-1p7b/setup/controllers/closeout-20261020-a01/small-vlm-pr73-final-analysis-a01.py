"""Postprocessing only: original summaries/bootstrap plus approved fixed 0.6B yardstick."""
from pathlib import Path
import os,sys,json,hashlib,gzip,shutil,datetime,math,subprocess
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');sys.dont_write_bytecode=True
REPO=Path('/Users/bytedance/Desktop/code/pr-73');sys.path.insert(0,str(REPO/'devtools'));import experiments,eval_stats,numpy as np
ID='2026-10-14-p1b-e11-factorial-1p7b';BASE=REPO/'experiments'/ID;NEW=Path('/tmp/small-vlm-pr73-closeout-originals-20261020');OLD=Path('/tmp/small-vlm-pr73-public-results-20261020');TMP=Path('/tmp/small-vlm-pr73-analysis-20261020-a01');RETAIN=Path('/tmp/small-vlm-pr73-retained-closeout-20261020-a01');EVID=BASE/'setup/evidence/closeout-20261020-a01';ARMS=['n-none','n-dist','x-none','x-dist','x-sig'];PAIR=[('prior','n-none','n-dist'),('interface-dist','n-dist','x-dist'),('interface-none','n-none','x-none'),('teacher','x-dist','x-sig')]
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def finite(v):
 if isinstance(v,float):assert math.isfinite(v)
 elif isinstance(v,dict):
  for x in v.values():finite(x)
 elif isinstance(v,list):
  for x in v:finite(x)
def notice(**v):print(json.dumps({'at':now(),**v}),flush=True)
TMP.mkdir();RETAIN.mkdir();EVID.mkdir(parents=True);index={}
for local in [OLD,NEW]:
 t=json.loads((local/'transfer-and-validation.json').read_text())
 for row in t['files_manifest']:
  p=local/row['relative'];b=p.read_bytes();assert len(b)==row['bytes'] and sha(b)==row['sha256'];index[str(p)]=row
# Keep every large original, including prepared/evaluate files collect intentionally supersedes.
retained=[]
for pstr,row in index.items():
 p=Path(pstr)
 if p.is_relative_to(NEW) and p.stat().st_size>262144:
  q=RETAIN/(row['relative']+'.gz');q.parent.mkdir(parents=True,exist_ok=True);b=p.read_bytes();g=gzip.compress(b,mtime=0);q.write_bytes(g);assert sha(gzip.decompress(q.read_bytes()))==row['sha256']
  retained.append({'source':row['source'],'raw_bytes':len(b),'raw_sha256':sha(b),'stored_bytes':len(g),'stored_sha256':sha(g),'local_path':str(q),'mirror_relative':row['relative']})
write(EVID/'retained-originals.json',{'at':now(),'originals_remain_on_nas':True,'files':retained})
shutil.copy2(NEW/'transfer-and-validation.json',EVID/'transfer-and-validation.json');shutil.copytree(NEW/'evidence',EVID/'terminal-evidence')
collected=[]
def collect_once(src,arm,kind):
 stage=TMP/'collect'/(arm+'-'+kind);spec=stage/'experiments'/ID/'README.md';spec.parent.mkdir(parents=True);shutil.copy2(BASE/'README.md',spec)
 experiments.collect(stage,ID,arm,src,kind)
 s=stage/'experiments'/ID/'results'/arm/kind;dest=BASE/'results'/arm/kind;assert not dest.exists();dest.mkdir(parents=True)
 m=json.loads((s/'collected.json').read_text());external=[]
 for name,r in m['files'].items():
  p=s/name;b=p.read_bytes();raw=gzip.decompress(b) if p.suffix=='.gz' else b;assert len(raw)==r['bytes'] and sha(raw)==r['sha256']
  original=src/(name[:-3] if p.suffix=='.gz' else name);source=index[str(original)]['source']
  if len(b)>524288:
   q=RETAIN/'collected'/arm/kind/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);assert sha(q.read_bytes())==sha(b)
   external.append({'collected_name':name,'source':source,'raw_bytes':len(raw),'raw_sha256':sha(raw),'stored_bytes':len(b),'stored_sha256':sha(b),'local_path':str(q)})
  else:
   q=dest/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
 shutil.copy2(s/'collected.json',dest/'collected.json')
 if external:write(dest/'retained-artifacts.json',{'originals_remain_on_nas':True,'files':external})
 collected.append({'arm':arm,'kind':kind,'source':str(src),'files':len(m['files']),'retained_files':len(external)})
for d in sorted((NEW/'gpu').iterdir()):
 arm,seed,step,kind,attempt=d.name.rsplit('-',4);step=int(step)
 comp=json.loads((NEW/'evidence/gpu'/d.name/'completion.json').read_text());assert comp['status']=='passed' and comp['exit_code']==comp['child_exit_code']==0
 if kind=='captions':
  cap=json.loads((d/'capeval-captions.json').read_text());meta=json.loads((d/'capeval-captions.metadata.json').read_text());assert len(cap)==300 and all(v.strip() for v in cap.values()) and meta['decoding']['max_new_tokens']==2048 and meta['decoding']['do_sample'] is False
 else:
  c=json.loads((d/'coco1000.json').read_text());assert len(c['rows'])==len({x['key'] for x in c['rows']})==1000
  r=eval_stats.read_jsonl(d/'recap256.jsonl');assert len(r)==len({x['key'] for x in r})==256
  assert json.loads((d/'geometry.json').read_text())['n_pairs']==(1000 if kind=='scores' else 256)
  cent=json.loads((d/'centroid_probe.json').read_text());assert cent['n_train']==cent['n_val']==5000
  if kind=='scores':
   for n,count in [('pope',9000),('sugarcrepe',7511),('imagenet100_zeroshot',1000)]:assert json.loads((d/'likelihood'/(n+'.json')).read_text())['n_items']==count
 for p in d.rglob('*'):
  if p.suffix=='.json':finite(json.loads(p.read_text()))
  elif p.suffix=='.jsonl':finite(eval_stats.read_jsonl(p))
 destarm=arm+'-s42'+('' if step==22667 else '-'+str(step));collect_once(d,destarm,kind)
 if step!=22667:
  summary=eval_stats.summarize(d);finite(summary);summary['source_output']=index[str(d/'coco1000.json')]['source'].rsplit('/',1)[0];summary['status']='milestone-complete';write(BASE/'results'/destarm/kind/'tier_a.json',summary)
for a in ARMS:
 collect_once(NEW/'judge'/a,a+'-s42','judge');collect_once(NEW/'train'/a,a+'-s42','train')
notice(phase='collected',units=len(collected))
views={};provenance={}
for a in ARMS:
 d=TMP/'views'/a;d.mkdir(parents=True);views[a]=d;provenance[a]=[]
 for kind in ['scores','captions']:
  source=(NEW/'gpu'/f'{a}-s42-22667-{kind}-a02') if a=='x-dist' else (OLD/'outputs'/f'{a}-s42-22667-{kind}-a01')
  for p in source.rglob('*'):
   if not p.is_file():continue
   rel=p.relative_to(source)
   if p.name in ['checkpoint-sha256.txt'] or p.name.startswith(('env-','timings-')):continue
   q=d/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);provenance[a].append({'relative':str(rel),**index[str(p)]})
 for p in (NEW/'judge'/a).glob('pass-*/verdicts.jsonl'):
  rows=eval_stats.read_jsonl(p);assert len(rows)==len({x['image_id'] for x in rows})==300 and all(x['status']=='ok' for x in rows) and sum(x['total1'] for x in rows)==14965
  q=d/'judge'/p.relative_to(NEW/'judge'/a);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);provenance[a].append({'view_relative':str(q.relative_to(d)),**index[str(p)]})
 summary=eval_stats.summarize(d);finite(summary);assert len(summary['measurements'])==8 and summary['capeval']['n_passes']==3 and summary['capeval']['n_images']==300
 summary['source_head']='b9cc0fa8649cf1719403fd80a2ed763f488cd7aa';summary['status']='final-complete';write(BASE/'results'/f'{a}-s42'/'tier_a.json',summary);notice(phase='summary',arm=a,primary=summary['coco1000']['caption_token']['nll_correct'])
write(EVID/'analysis-inputs.json',{'at':now(),'files':provenance,'eval_stats_sha256':sha((REPO/'devtools/eval_stats.py').read_bytes()),'bootstrap_draws':10000,'bootstrap_seed':20261014,'scientific_reruns':0})
baserepo=Path('/Users/bytedance/Desktop/code/pr-50');bid='2026-10-14-p1a-e11-factorial-0p6b';baseline={};records=[]
for a in ARMS:
 baseline[a]=[]
 for seed in [42,43]:
  p=baserepo/'experiments'/bid/'results'/f'{a}-s{seed}'/'tier_a.json';b=p.read_bytes();baseline[a].append(json.loads(b));records.append({'arm':a,'seed':seed,'source':str(p),'bytes':len(b),'sha256':sha(b)})
spreads={}
for name,path in eval_stats.HEADLINE:
 vals={a:[eval_stats._dig(s,path) for s in baseline[a]] for a in ARMS}
 if any(v is None for x in vals.values() for v in x):continue
 ranges={a:abs(v[1]-v[0]) for a,v in vals.items()};spreads[name]={'values':vals,'within_arm_spreads':ranges,'maximum_within_arm_spread':max(ranges.values())}
primary='coco1000.caption_token.nll_correct';assert abs(spreads[primary]['maximum_within_arm_spread']-0.02035758134372756)<1e-12
write(EVID/'baseline-0p6b.json',{'source_head':subprocess.check_output(['git','-C',str(baserepo),'rev-parse','HEAD'],text=True).strip(),'files':records,'metrics':spreads,'spec_numeric_primary_spread':0.0059,'discrepancy':'0.0059 matches the distilled pair maximum; the maximum across all five arms is 0.02035758134372756. Report both thresholds without silently changing the approved spec.'})
analysis=BASE/'results'/'factorial-analysis';analysis.mkdir();decisions={}
for label,a,b in PAIR:
 notice(phase='compare-start',contrast=label)
 paired=eval_stats.compare(views[a],views[b],10000)
 # compare() caps POPE at 2000; use its unchanged public helper to honor the spec's 10000.
 paired['pope']=eval_stats.pope_paired_auroc(eval_stats.read_jsonl(views[a]/'likelihood/pope.jsonl'),eval_stats.read_jsonl(views[b]/'likelihood/pope.jsonl'),10000)
 finite(paired);write(analysis/(label+'-paired.json'),paired);decisions[label]={'a':a,'b':b,'metrics':{}}
 for name,meta in spreads.items():
  path=eval_stats.HEADLINE_COMPARE.get(name)
  if not path:continue
  stat=eval_stats._dig(paired,path)
  if not isinstance(stat,dict) or 'difference' not in stat:continue
  old=np.mean(meta['values'][b])-np.mean(meta['values'][a]);spread=meta['maximum_within_arm_spread'];delta=stat['difference']
  def decision(s):
   if stat['excludes_zero'] and abs(delta)>2*s:return 'counts'
   if s<abs(delta)<=2*s:return 'unresolved-between-one-and-two-spreads'
   if not stat['excludes_zero']:return 'unresolved-CI-includes-zero'
   return 'within-one-spread'
  ent={'difference_1p7b':delta,'difference_0p6b':float(old),'change_1p7b_minus_0p6b':delta-float(old),'ci95_1p7b':stat['ci95'],'ci_excludes_zero':stat['excludes_zero'],'spread_0p6b_all_five_arms':spread,'verdict_all_five_arms':decision(spread)}
  if name==primary:ent.update(spec_numeric_spread=0.0059,verdict_spec_numeric_spread=decision(0.0059))
  decisions[label]['metrics'][name]=ent
 notice(phase='compare-complete',contrast=label,primary=decisions[label]['metrics'][primary])
write(analysis/'decisions.json',{'at':now(),'single_seed_1p7b':42,'baseline_seeds_0p6b':[42,43],'draws':10000,'seed':20261014,'method':'approved eval_stats.compare and pope_paired_auroc; experiment-local fixed baseline yardstick adapter because eval_stats.decide requires two seeds','contrasts':decisions})
write(EVID/'collection-validation.json',{'at':now(),'status':'passed','new_collections':collected,'all_raw_and_collected_bytes_verified':True,'gpu_units_complete':30,'milestones_complete':20,'caption_sets_complete':5,'judge_passes_complete':15,'all_numeric_values_finite':True,'no_new_gpu_or_judge_calls':True})
notice(phase='completed',experiment_bytes=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file()))
