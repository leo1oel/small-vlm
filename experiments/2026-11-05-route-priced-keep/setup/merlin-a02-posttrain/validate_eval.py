"""Validate prescribed existing-shape SMA-62 outputs without changing scores."""
import json
import math
import sys
from pathlib import Path
from contract_eval import sha,shape

def finite(x):
    if isinstance(x,float):assert math.isfinite(x),'non-finite result'
    elif isinstance(x,dict):
        for v in x.values():finite(v)
    elif isinstance(x,list):
        for v in x:finite(v)
def validate_coco(d,cp):
    finite(d);assert d['checkpoint']==str(cp) and d.get('self_distill_path','single')=='single' and d['sdpa_backend']=='math'
    rows=d['rows'];assert len(rows)==len({r['key'] for r in rows})==1000
    conds=['correct','shuffled','blank'];assert d['aggregate']['conditions']==conds
    total=sum(r['target_tokens']-1 for r in rows);assert total>0
    for i,cond in enumerate(conds):
        n=sum(r[cond+'_nll_sum']-r[cond+'_eos_nll'] for r in rows)
        assert math.isclose(n/total,d['aggregate']['caption_token_weighted_nll'][i],abs_tol=1e-10,rel_tol=1e-10)
    keep=d['image_depth_router']['keep_fraction_per_layer'];assert len(keep)==28 and all(0<=v<=1 for v in keep)
    return dict(caption_token_nll=d['aggregate']['caption_token_weighted_nll'][0],inference_keep=d['image_depth_router']['mean_keep_fraction'])
def validate_probe(p,cp):
    p=Path(p);d=json.loads(p.read_text());finite(d)
    assert d['checkpoint']==str(cp) and d['sdpa_backend']=='math' and d['layers']==28 and d['images']==200
    assert len(d['per_image'])==200 and len(d['skip'])==len(d['keep_fraction_per_layer'])==28
    assert d['pass_through_router'] is False and 'static_curve' not in d and 'static_per_image' not in d
    return dict(status='passed',path=str(p),sha256=sha(p),bytes=p.stat().st_size,images=200,layers=28)
def main():
    config,step,cp,dest=sys.argv[1:];step=int(step);c=json.loads(Path(config).read_text());shape(c)
    E=Path(next(i['eval_dir'] for i in c['checkpoints'] if i['step']==step));files=[]
    def read(n,lines=False):
        p=E/n;d=[json.loads(x) for x in p.read_text().splitlines() if x] if lines else json.loads(p.read_text());finite(d)
        files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)));return d
    values=validate_coco(read('coco1000.json'),cp)
    rows=read('recap256.jsonl',True);header=read('recap256.header.json');assert len(rows)==len({r['key'] for r in rows})==256
    assert header['checkpoint']==cp and header.get('self_distill_path','single')=='single' and header['dtype']=='fp32'
    assert all(all(k in r for k in ['image','gray','shuffled']) for r in rows)
    geom=read('geometry.json');assert geom['checkpoint']==cp and geom['n_pairs']==(1000 if step==22667 else 256)
    centroid=read('centroid_probe.json');assert centroid['checkpoint']==cp and centroid['n_train']==5000 and centroid['n_val']==5000
    counts={};captions=0
    if step==22667:
        for task,n in [('pope',9000),('sugarcrepe',7511),('imagenet100_zeroshot',1000)]:
            d=read('likelihood/'+task+'.json');rr=read('likelihood/'+task+'.jsonl',True)
            assert d['scorer']['checkpoint']==cp and d['scorer'].get('self_distill_path','single')=='single' and d['limit']==0
            assert d['n_items']==len(rr)==len({r['key'] for r in rr})==n;counts[task]=n
            if task=='pope':assert len({r['image_key'] for r in rr})==500
        cap=read('capeval-captions.json');meta=read('capeval-captions.metadata.json');read('capeval-caption-stats.json')
        assert len(cap)==meta['num_images']==300 and all(isinstance(v,str) and v.strip() for v in cap.values())
        assert meta['checkpoint']==cp and meta.get('self_distill_path','single')=='single'
        assert meta['decoding']['max_new_tokens']==2048 and meta['decoding']['do_sample'] is False;captions=300
    read('tier_a.json')
    result=dict(status='passed',head=c['head'],arm=c['arm'],profile=c['profile'],step=step,checkpoint=cp,self_distill_path='single',coco_images=1000,recap_images=256,geometry_pairs=geom['n_pairs'],centroid_train=5000,centroid_val=5000,likelihood_items=counts,caption_count=captions,pending_judge_passes=3 if step==22667 else 0,files=files,scientific_acceptance=False,**values)
    with Path(dest).open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='files'}))
if __name__=='__main__':main()
