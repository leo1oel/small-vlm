"""Verify complete per-item files and report the prescribed comparator anchors."""
import gzip,json,math,sys
from pathlib import Path
from contract_eval import sha

def load(p):
 p=Path(p);b=gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes();return json.loads(b)
def finite(x):
 if isinstance(x,float):assert math.isfinite(x),'non-finite result'
 elif isinstance(x,dict):
  for v in x.values():finite(v)
 elif isinstance(x,list):
  for v in x:finite(v)
def caption_anchor(current,old):
 a={r['key']:r for r in current['rows']};b={r['key']:r for r in old['rows']};assert len(a)==len(b)==1000 and set(a)==set(b)
 delta={}
 for cond in ['correct','shuffled','blank']:
  errors=[]
  for k,r in a.items():
   ref=b[k];assert (r['target_tokens'],r['donor_key'])==(ref['target_tokens'],ref['donor_key'])
   errors.append(abs((r[cond+'_nll_sum']-r[cond+'_eos_nll'])/(r['target_tokens']-1)-(ref[cond+'_nll_sum']-ref[cond+'_eos_nll'])/(ref['target_tokens']-1)))
  delta[cond]=max(errors)
 return dict(status='passed' if max(delta.values())<=1e-4 else 'miss',tolerance_nats_per_image=1e-4,max_abs=delta)
def recap_anchor(current,old):
 delta=abs(current['recap256']['nll_image']['value']-old['recap256']['nll_image']['value'])
 assert math.isfinite(delta)
 return dict(status='passed' if delta<=.001 else 'miss',tolerance_nats=.001,absolute_difference=delta)
def period_free(summary,rows):
 assert len(rows)==len({r['key'] for r in rows})==1000
 assert all(r['correct_no_period'] in (0,1,False,True) for r in rows)
 value=sum(r['correct_no_period'] for r in rows)/len(rows)
 assert math.isclose(summary['summary']['top1_no_period']['value'],value,rel_tol=0,abs_tol=1e-12)
 return value

def main():
 config,cp,dest=map(Path,sys.argv[1:]);c=load(config);S=config.parent.parent;E=Path(c['eval_dir']);files=[]
 def read(n,lines=False):
  p=E/n;d=[json.loads(x) for x in p.read_text().splitlines() if x] if lines else load(p);finite(d);files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)));return d
 path=c['self_distill_path'];co=read('coco1000.json');assert co['checkpoint']==str(cp) and co['self_distill_path']==path and co['sdpa_backend']=='math'
 rows=co['rows'];assert len(rows)==len({r['key'] for r in rows})==1000
 for tag,count_key,suffix in [('caption','target_tokens','nll_sum'),('content','content_tokens','content_nll_sum')]:
  total=sum(r[count_key]-(1 if tag=='caption' else 0) for r in rows);assert total>0
  values=co['aggregate'][tag+'_token_weighted_nll'];assert len(values)==3
  for i,cond in enumerate(['correct','shuffled','blank']):
   n=sum(r[cond+'_'+suffix]-(r[cond+'_eos_nll'] if tag=='caption' else 0) for r in rows)
   assert math.isclose(n/total,values[i],rel_tol=1e-10,abs_tol=1e-10)
 recap=read('recap256.jsonl',True);header=read('recap256.header.json');assert len(recap)==len({r['key'] for r in recap})==256
 assert header['checkpoint']==str(cp) and header['self_distill_path']==path and header['dtype']=='fp32'
 counts={}
 for task,n in [('pope',9000),('sugarcrepe',7511),('imagenet100_zeroshot',1000)]:
  s=read('likelihood/'+task+'.json');rr=read('likelihood/'+task+'.jsonl',True)
  assert s['scorer']['checkpoint']==str(cp) and s['scorer']['self_distill_path']==path and s['limit']==0
  assert s['n_items']==len(rr)==len({r['key'] for r in rr})==n;counts[task]=n
  if task=='pope':assert len({r['image_key'] for r in rr})==500
  if task=='imagenet100_zeroshot':period_free_top1=period_free(s,rr)
 if path=='two_pass':
  cap=read('capeval-captions.json');meta=read('capeval-captions.metadata.json');read('capeval-caption-stats.json')
  assert len(cap)==meta['num_images']==300 and all(isinstance(v,str) and v.strip() for v in cap.values())
  assert meta['checkpoint']==str(cp) and meta['self_distill_path']=='two_pass' and meta['decoding']['max_new_tokens']==2048 and meta['decoding']['do_sample'] is False
 else:
  for n in ['geometry.json','centroid_probe.json']:read(n)
  from eval_stats import load_judge_passes
  judge=load_judge_passes(E/'judge');assert len(judge)==300 and all(v.shape==(3,3) for v in judge.values())
  for f in (E/'judge').rglob('*'):
   if f.is_file():files.append(dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)))
 tier=read('tier_a.json');ref=S/'accepted'/c['arm'];anchor=caption_anchor(co,load(ref/'coco1000.json.gz'))
 headline=recap_anchor(tier,load(ref/'tier_a.json'))
 report=dict(status='passed',head=c['head'],arm=c['arm'],checkpoint=str(cp),self_distill_path=path,coco_images=1000,recap_images=256,likelihood_items=counts,period_free_top1=period_free_top1,captions=0,reused_judge_passes=3,pending_judge_passes=0,caption_anchor=anchor,scoring_anchor=headline,needs_anchor_report=anchor['status']!='passed' or headline['status']!='passed',anchor_miss_policy='Report miss; within-merlin contrasts stand',files=files,scientific_acceptance=False)
 with dest.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps({k:v for k,v in report.items() if k!='files'}))
if __name__=='__main__':main()
