"""Accept only complete approved held-out outputs; no scientific transformations."""
import json,math,sys
from pathlib import Path
from contract_eval import sha,shape
from diagnostic_protocol import result as protocol_result

def finite(x):
 if isinstance(x,float):assert math.isfinite(x),'non-finite result'
 elif isinstance(x,dict):
  for v in x.values():finite(v)
 elif isinstance(x,list):
  for v in x:finite(v)

def coco(d,checkpoint,path):
 protocol_result(d)
 finite(d);assert d['checkpoint']==str(checkpoint) and d['self_distill_path']==path and d['sdpa_backend']=='math'
 rows=d['rows'];assert len(rows)==len({r['key'] for r in rows})==1000
 conditions=['correct','shuffled','blank'];assert d['aggregate']['conditions']==conditions
 for tag,count_key,suffix in [('caption','target_tokens','nll_sum'),('content','content_tokens','content_nll_sum')]:
  total=sum(r[count_key]-(1 if tag=='caption' else 0) for r in rows);assert total>0
  values=d['aggregate'][tag+'_token_weighted_nll'];assert len(values)==3
  for i,cond in enumerate(conditions):
   numerator=sum(r[cond+'_'+suffix]-(r[cond+'_eos_nll'] if tag=='caption' else 0) for r in rows)
   assert math.isclose(numerator/total,values[i],rel_tol=1e-10,abs_tol=1e-10)
 return dict(caption_token_nll=d['aggregate']['caption_token_weighted_nll'][0],content_token_nll=d['aggregate']['content_token_weighted_nll'][0])

def main():
 config,cp,dest=map(Path,sys.argv[1:]);c=json.loads(config.read_text());shape(c);E=Path(c['eval_dir']);files=[]
 def read(n,lines=False):
  p=E/n;d=[json.loads(x) for x in p.read_text().splitlines() if x] if lines else json.loads(p.read_text());finite(d);files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)));return d
 values=coco(read('coco1000.json'),cp,c['self_distill_path']);counts={};recap_count=0;caption_count=0
 if c['profile']!='single-diagnostic':
  rows=read('recap256.jsonl',True);header=read('recap256.header.json');assert len(rows)==len({r['key'] for r in rows})==256
  assert header['checkpoint']==str(cp) and header['self_distill_path']=='two_pass' and header['dtype']=='fp32'
  assert all(all(k in r for k in ['image','gray','shuffled']) for r in rows);recap_count=256
 if c['profile']=='final':
  for task,n in [('pope',9000),('sugarcrepe',7511),('imagenet100_zeroshot',1000)]:
   d=read('likelihood/'+task+'.json');rows=read('likelihood/'+task+'.jsonl',True)
   assert d['scorer']['checkpoint']==str(cp) and d['scorer']['self_distill_path']=='two_pass' and d['limit']==0
   assert d['n_items']==len(rows)==len({r['key'] for r in rows})==n;counts[task]=n
   if task=='pope':assert len({r['image_key'] for r in rows})==500
  cap=read('capeval-captions.json');meta=read('capeval-captions.metadata.json');read('capeval-caption-stats.json')
  assert len(cap)==meta['num_images']==300 and all(isinstance(v,str) and v.strip() for v in cap.values())
  assert meta['checkpoint']==str(cp) and meta['self_distill_path']=='two_pass' and meta['decoding']['max_new_tokens']==2048 and meta['decoding']['do_sample'] is False;caption_count=300
 read('tier_a.json')
 report=dict(status='passed',head=c['head'],arm=c['arm'],checkpoint=str(cp),self_distill_path=c['self_distill_path'],profile=c['profile'],step=c['step'],coco_images=1000,recap_images=recap_count,likelihood_items=counts,caption_count=caption_count,pending_judge_passes=3 if c['profile']=='final' else 0,files=files,scientific_acceptance=False,**values)
 with dest.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps({k:v for k,v in report.items() if k!='files'}))
if __name__=='__main__':main()
