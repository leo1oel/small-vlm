"""Offline original comparisons plus paired image-use fractions; no GPU/API calls."""
import datetime,gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
T=Path('/Users/bytedance/Desktop/code/pr-51');ID='2026-10-14-p1a-n2-cross-wiring';E=T/'experiments'/ID
REF=Path('/Users/bytedance/Desktop/code/pr-50/experiments/2026-10-14-p1a-e11-factorial-0p6b/results')
D=E/'results/campaign-statistics-20261018-a01';INPUT=Path('/tmp/small-vlm-pr51-statistics-raw-inputs-20261018-a01')
sha=lambda b:hashlib.sha256(b).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
assert not INPUT.exists() and not D.exists();INPUT.mkdir();D.mkdir()
provenance=[]
names=[f'{arm}-s{seed}{suffix}' for arm in ('n2a','n2b') for seed in (42,43) for suffix in ('','-500','-1000')]
names += [f'{arm}-s{seed}' for arm in ('n-dist','x-sig') for seed in (42,43)]
for name in names:
    src=(E/'results' if name.startswith('n2') else REF)/name;dst=INPUT/name;dst.mkdir()
    manifest=src/'collected.json';m=read(manifest)
    provenance.append({'source':str(manifest),'bytes':manifest.stat().st_size,'sha256':sha(manifest.read_bytes())})
    for n,f in m['files'].items():
        q=src/n
        if not q.exists():
            assert n=='capeval-captions.json.gz' and not name.startswith('n2');continue
        assert '.private.' not in str(q)
        raw=gzip.decompress(q.read_bytes()) if n.endswith('.gz') else q.read_bytes()
        assert len(raw)==f['bytes'] and sha(raw)==f['sha256']
        r=dst/(n[:-3] if n.endswith('.gz') else n);r.parent.mkdir(parents=True,exist_ok=True);r.write_bytes(raw)
        provenance.append({'source':str(q),'raw_bytes':len(raw),'raw_sha256':sha(raw),'stored_sha256':sha(q.read_bytes())})
sys.path.insert(0,str(T/'devtools'));import eval_stats as s
assert s.DRAWS==10000 and s.SEED==20261014
assert sha((T/'devtools/eval_stats.py').read_bytes())=='749609046160761f96bb7d4bb9e5e4330a23dea75c17e0dd7fbf56d65b41631e'
s.write_json(D/'invoked.json',{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'script_sha256':sha(Path(__file__).read_bytes()),'stats_source_sha256':sha((T/'devtools/eval_stats.py').read_bytes()),'draws':s.DRAWS,'bootstrap_seed':s.SEED,'matched_training_seeds':[42,43],'gpu_calls':0,'judge_calls':0,'inputs':provenance})
for arm,ref in [('n2a','x-sig'),('n2b','n-dist')]:
    pairs=[('reference',[INPUT/f'{ref}-s{x}' for x in (42,43)],[INPUT/f'{arm}-s{x}' for x in (42,43)]),('1000-to-2000',[INPUT/f'{arm}-s{x}-1000' for x in (42,43)],[INPUT/f'{arm}-s{x}' for x in (42,43)]),('500-to-1000',[INPUT/f'{arm}-s{x}-500' for x in (42,43)],[INPUT/f'{arm}-s{x}-1000' for x in (42,43)])]
    for label,da,db in pairs:
        for a,b in zip(da,db):
            ra,rb=s.recap_rows(a/'recap256.jsonl'),s.recap_rows(b/'recap256.jsonl')
            assert len(ra['keys'])==256 and np.array_equal(ra['keys'],rb['keys']) and np.array_equal(ra['tokens'],rb['tokens'])
        v=s.decide(da,db);s.write_json(D/(arm+'-'+label+'.json'),v)
        print(json.dumps({'comparison':arm+'-'+label,'primary':v['metrics']['recap256.gap_shuffled']}),flush=True)
fractions={};description={}
for arm,ref in [('n2a','x-sig'),('n2b','n-dist')]:
    rows=[];milestones={}
    for seed in (42,43):
        a=s.recap_rows(INPUT/f'{ref}-s{seed}/recap256.jsonl');b=s.recap_rows(INPUT/f'{arm}-s{seed}/recap256.jsonl')
        idx=s._indices(256,s.DRAWS,s.SEED);ga=a['shuffled']-a['image'];gb=b['shuffled']-b['image']
        ref_draw=ga[idx].sum(1)/a['tokens'][idx].sum(1);arm_draw=gb[idx].sum(1)/b['tokens'][idx].sum(1)
        assert np.all(ref_draw>0)
        fraction=float((gb.sum()/b['tokens'].sum())/(ga.sum()/a['tokens'].sum()))
        rows.append({'seed':seed,'fraction':fraction,'ci95':[float(x) for x in np.quantile(arm_draw/ref_draw,[.025,.975])],'reference_gap':float(ga.sum()/a['tokens'].sum()),'arm_gap':float(gb.sum()/b['tokens'].sum()),'n_images':256})
        milestones[str(seed)]={}
        for step,suffix in [(500,'-500'),(1000,'-1000'),(2000,'')]:
            v=read(INPUT/f'{arm}-s{seed}{suffix}/tier_a.json')
            milestones[str(seed)][str(step)]=v['recap256']['gap_shuffled']
        v=read(INPUT/f'{arm}-s{seed}/tier_a.json');description[f'{arm}-s{seed}']={k:v[k] for k in ('coco1000','recap256','capeval')}
    fractions[arm]={'reference':ref,'seeds':rows,'mean_of_seed_fractions':float(np.mean([x['fraction'] for x in rows])),'ratio_of_seed_mean_gaps':float(np.mean([x['arm_gap'] for x in rows])/np.mean([x['reference_gap'] for x in rows])),'milestones':milestones}
s.write_json(D/'image-use-fractions.json',{'method':'Per-seed paired image bootstrap of ratio of pooled per-token shuffled-minus-image gaps; 10000 draws, seed 20261014. Seed means descriptive, no extra cross-seed CI. Original decide outputs retained separately.','arms':fractions})
s.write_json(D/'descriptive-results.json',description)
s.write_json(D/'completion.json',{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed','comparisons':6,'gpu_calls':0,'judge_calls':0,'files':{p.name:sha(p.read_bytes()) for p in D.glob('*.json')}})
print(json.dumps({'fractions':fractions}),flush=True)
