"""All prescribed SMA-66 20-item single/two-pass scoring and decoding checks."""
import json,math
from pathlib import Path
from contract_eval import sha

def finite(x):
    if isinstance(x,float):assert math.isfinite(x),'non-finite evaluation value'
    elif isinstance(x,dict):
        for v in x.values():finite(v)
    elif isinstance(x,list):
        for v in x:finite(v)

def validate(passed,read=None):
    cp=passed['checkpoint']; ev=Path(passed['output_dir']); files=[]; path=passed['self_distill_path']; assert path in ('single','two_pass')
    def load(name,lines=False):
        p=ev/name
        d=([json.loads(l) for l in p.read_text().splitlines() if l] if lines else json.loads(p.read_text())) if read is None else read(p,lines=lines)
        finite(d);files.append({'path':str(p),'sha256':sha(p)});return d
    coco=load('coco1000.json');assert coco['checkpoint']==cp and coco['self_distill_path']==path and coco['sdpa_backend']=='math'
    rows=coco['rows'];assert len(rows)==len({r['key'] for r in rows})==20
    conditions=['correct','shuffled','blank'];assert coco['aggregate']['conditions']==conditions
    for tag,count_key,sum_suffix in [('caption','target_tokens','nll_sum'),('content','content_tokens','content_nll_sum')]:
        total=sum(r[count_key]-(1 if tag=='caption' else 0) for r in rows);assert total>0
        values=coco['aggregate'][tag+'_token_weighted_nll'];assert len(values)==3
        for i,c in enumerate(conditions):
            n=sum(r[c+'_'+sum_suffix]-(r[c+'_eos_nll'] if tag=='caption' else 0) for r in rows)
            assert math.isclose(n/total,values[i],rel_tol=1e-10,abs_tol=1e-10)
    recap=load('recap256.jsonl',True);header=load('recap256.header.json')
    assert header['checkpoint']==cp and header.get('self_distill_path','single')==path and header['dtype']=='fp32'
    assert len(recap)==len({r['key'] for r in recap})==20
    assert all(all(k in r for k in ['image','gray','shuffled']) for r in recap)
    likelihood={}
    for task in ['pope','sugarcrepe','imagenet100_zeroshot']:
        s=load('likelihood/'+task+'.json');r=load('likelihood/'+task+'.jsonl',True)
        assert s['scorer']['checkpoint']==cp and s['scorer']['self_distill_path']==path and s['limit']==20
        assert len(r)==len({v['key'] for v in r})==s['n_items']>0
        if task=='pope':assert len(r)==360 and len({v['image_key'] for v in r})==20
        elif task=='sugarcrepe':
            from collections import Counter
            assert len(r)==14 and len(Counter(v['subset'] for v in r))==7 and set(Counter(v['subset'] for v in r).values())=={2}
        else:
            assert len(r)==20 and all(v.get('correct_no_period') in (0,1) for v in r)
            assert math.isclose(s['summary']['top1_no_period']['value'],sum(v['correct_no_period'] for v in r)/20,rel_tol=0,abs_tol=1e-12)
        likelihood[task]=s['n_items']
    if path=='single':
        geometry=load('geometry.json');centroid=load('centroid_probe.json')
        assert geometry['n_pairs']==20 and centroid['n_train']==centroid['n_val']==100
    captions=load('capeval-captions.json');meta=load('capeval-captions.metadata.json');stats=load('capeval-caption-stats.json')
    assert len(captions)==20 and all(isinstance(v,str) and v.strip() for v in captions.values())
    assert meta['checkpoint']==cp and meta['num_images']==20 and meta['self_distill_path']==path
    assert meta['decoding']['max_new_tokens']==2048 and meta['decoding']['do_sample'] is False
    return dict(status='passed',checkpoint=cp,source_checkpoint=passed['source_checkpoint'],output_dir=str(ev),samples=20,self_distill_path=path,caption_count=20,max_new_tokens=2048,likelihood_items=likelihood,coco_nll=coco['aggregate']['caption_token_weighted_nll'][0],files=files,judge_required=True,formal_allowed=False)
