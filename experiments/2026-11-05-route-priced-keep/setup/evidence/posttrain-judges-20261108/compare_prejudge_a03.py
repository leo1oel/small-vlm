"""Approved CPU comparisons of existing final scores; CAPEval remains explicitly pending."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

D=Path(__file__).parent;R=D/'approved';A=D/'collected-posttrain-a03';E=A/'outputs/eval';refs=D/'compare-references-a03'
C=D/'compare-prejudge-a03';C.mkdir()
assert subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip()=='419d042f66a2e0538ebfd07ad592edc47855dee6'
assert not subprocess.check_output(['git','-C',str(R),'status','--porcelain'],text=True).strip()
rv=json.loads((refs/'reference-validation.json').read_text());assert rv['status']=='passed'
for f in rv['files']:
 b=(refs/f['name']).read_bytes();assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256']
audit=json.loads((A/'cpu-audit/summary.json').read_text());assert audit['status']=='passed'
sys.path.insert(0,str(R/'devtools'))
from eval_stats import coco1000_rows,DRAWS,SEED
assert DRAWS==10000 and SEED==20261014
arms=dict(P3='x-route-priced-l009',P5='x-route-priced-l015',P8='x-route-priced-l024',P5h='x-route-priced-l015-held')
paths={k:E/(v+'-s42')/'coco1000.json' for k,v in arms.items()}
paths.update(P=refs/'P/coco1000.json.gz',Q=refs/'Q/coco1000.json.gz',X=refs/'X/coco1000.json.gz')
rows={k:coco1000_rows(p) for k,p in paths.items()}
ref={k:t for k,t in zip(rows['X']['keys'],rows['X']['caption_tokens'],strict=True)}
for label,row in rows.items():
 assert len(row['keys'])==len(set(row['keys']))==1000
 assert {k:t for k,t in zip(row['keys'],row['caption_tokens'],strict=True)}==ref,label
calls=[]
def call(args):
 p=subprocess.run([sys.executable,*map(str,args)],cwd=R,capture_output=True,text=True,timeout=240)
 assert p.returncode==0,(str(args[0]),p.returncode,hashlib.sha256(p.stderr.encode()).hexdigest())
 calls.append(dict(argv=[str(x) for x in args],exit_code=0,stdout_sha256=hashlib.sha256(p.stdout.encode()).hexdigest()))
args=[R/'devtools/image_router_probe.py','compare','--ceiling',refs/'x-dist-static-pr96.json.gz','--reference',paths['X']]
for label in ['P','Q','P3','P5','P8','P5h']:args+=['--arm',label+'='+str(paths[label])]
args+=['--output',C/'router-compare.json'];call(args)
for label,arm in arms.items():
 for baseline in ['X','P']:
  call([R/'devtools/eval_stats.py','compare',refs/baseline,E/(arm+'-s42'),'--output',C/(label+'-vs-'+baseline+'.json')])
call([R/'devtools/eval_stats.py','compare',E/(arms['P5']+'-s42'),E/(arms['P5h']+'-s42'),'--output',C/'P5h-vs-P5.json'])
probe=json.loads((C/'router-compare.json').read_text());assert probe['anchor']['images']==1000 and probe['anchor']['max_abs_image_difference']<1e-4
summary={}
for label,arm in arms.items():
 p=probe['arms'][label];diff=p['nll_minus_reference'];s=p['nll_minus_reference_minus_static_paired'];against_p=json.loads((C/(label+'-vs-P.json')).read_text())['coco1000']['caption_token']['nll_correct']
 assert diff['n']==1000 if 'n' in diff else diff['n_images']==1000
 d=json.loads((C/(label+'-vs-X.json')).read_text());nll=d['coco1000']['caption_token']['nll_correct'];assert nll==diff
 counts=lambda x: ((x['ci95'][0]>0 or x['ci95'][1]<0) and abs(x['difference'])>0.012)
 summary[label]=dict(arm=arm,caption_nll=float(rows[label]['caption_nll'][:,0].sum()/rows[label]['caption_tokens'].sum()),inference_keep=p['mean_keep'],nll_vs_x=diff,nll_vs_p=against_p,static_ceiling_at_keep=p['static_ceiling_at_keep'],delta_minus_static=s,rho_keep_skip=p['rho_keep_skip'],costly_kept=p['costly_kept'],quality_gate=diff['difference']<=0.03,compute_gate=p['mean_keep']<=0.5,nll_difference_counts=counts(diff),delta_minus_static_counts=counts(s),capeval_gate='pending three prescribed judge passes',final_verdict='pending CAPEval')
report=dict(status='passed',stage='prejudge partial comparison',head=audit['head'],bootstrap_draws=DRAWS,bootstrap_seed=SEED,identical_keys_and_caption_token_counts=1000,arms=summary,static_anchor=probe['anchor'],code_sources={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [R/'devtools/image_router_probe.py',R/'devtools/eval_stats.py']},calls=calls,scientific_acceptance=False,caveat='Intervals are paired over images and do not include training-seed variation. CAPEval and remaining milestone evaluations are not yet included.')
(C/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'status':'passed','arms':summary}))
