"""Audit the retained 12 passes and apply the pre-registered paired comparisons, on CPU only."""
from pathlib import Path
import datetime,hashlib,json,math,shutil,subprocess,sys
import numpy as np
D=Path(__file__).parent;R=D/'approved';J=D/'collected-judges-a03';B=D/'collected-posttrain-a03';F=D/'compare-final-judges-a04';refs=D/'compare-references-a03'
if F.exists():raise SystemExit('existing comparison; inspect instead of replay')
head='419d042f66a2e0538ebfd07ad592edc47855dee6'
assert subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip()==head
assert not subprocess.check_output(['git','-C',str(R),'status','--porcelain'],text=True).strip()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for root,recname in [(J,'collection.json'),(B,'collection-recovery.json')]:
 rec=json.loads((root/recname).read_text());assert rec['status']=='passed'
 for f in rec['files']:
  p=root/f['name'];assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256']
rv=json.loads((refs/'reference-validation.json').read_text());assert rv['status']=='passed'
for f in rv['files']:
 p=refs/f['name'];assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256']
sys.path.insert(0,str(R/'devtools'));import eval_stats as stats
assert stats.DRAWS==10000 and stats.SEED==20261014
F.mkdir();E=F/'arms';E.mkdir();rows=[]
labels={'P3':'x-route-priced-l009','P5':'x-route-priced-l015','P8':'x-route-priced-l024','P5h':'x-route-priced-l015-held'}
configs={json.loads(p.read_text())['arm']:json.loads(p.read_text()) for p in (D/'final-judge-package-a03/configs').glob('*.json')}
for label,arm in labels.items():
 name=arm+'-s42';src=B/'outputs/eval'/name;target=E/name;shutil.copytree(src,target)
 new=J/'outputs'/name
 assert not (target/'judge').exists();shutil.copytree(new/'judge',target/'judge');shutil.copy2(new/'tier_a.json',target/'tier_a.json')
 captions=json.loads((target/'capeval-captions.json').read_text());assert len(captions)==300 and all(isinstance(x,str) and x.strip() for x in captions.values())
 passes=[]
 for k in range(1,4):
  p=target/'judge'/('pass-'+str(k));meta=json.loads((p/'judge_metadata.json').read_text());verdicts=[json.loads(l) for l in (p/'verdicts.jsonl').read_text().splitlines() if l]
  assert meta['num_images']==300 and meta['captions']==configs[name]['captions']
  assert len(verdicts)==300 and len(set(v['image_id'] for v in verdicts))==300 and set(v['image_id'] for v in verdicts)==set(captions)
  assert all(v['status']=='ok' and v['total1']>0 and all(v[n]>=0 for n in ('yes1','no1','not_mentioned1')) and v['yes1']+v['no1']+v['not_mentioned1']==v['total1'] for v in verdicts)
  errors=json.loads((p/'judge_errors.json').read_text());assert errors['failed']==0
  metrics=json.loads((p/'metrics.json').read_text());summary=metrics['models']['2026-11-05-route-priced-keep-'+name]['summary'];assert summary['n_images']==300 and all(math.isfinite(summary[n]) for n in ('C','P'))
  passes.append(dict(pass_number=k,images=300,errors=0))
 jp=stats.load_judge_passes(target/'judge');assert jp['counts'].shape==(3,300,3)
 xp=stats.load_judge_passes(refs/'X/judge');assert np.array_equal(jp['images'],xp['images'])
 recomputed=stats.capeval_summary(jp);tier=json.loads((target/'tier_a.json').read_text())
 for n in ('C','P','yes_rate'):
  np.testing.assert_allclose(recomputed[n]['mean_over_passes'],tier['capeval'][n]['mean_over_passes'],rtol=0,atol=1e-10)
  np.testing.assert_allclose(recomputed[n]['ci95_two_level'],tier['capeval'][n]['ci95_two_level'],rtol=0,atol=1e-10)
 rows.append(dict(label=label,arm=arm,images=300,passes=passes,recomputed=recomputed))
old=json.loads((D/'compare-prejudge-a03/validation.json').read_text());assert old['status']=='passed' and old['head']==head
comparisons={};results={}
for label,arm in labels.items():
 for baseline in ('X','P'):
  result=stats.compare(refs/baseline,E/(arm+'-s42'));assert result['capeval']['n_images']==300 and result['capeval']['passes']==[3,3] and result['capeval']['draws']==10000
  assert result['coco1000']['caption_token']['nll_correct']==old['arms'][label]['nll_vs_'+baseline.lower()]
  (F/(label+'-vs-'+baseline+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');comparisons[label+'-vs-'+baseline]=result
 c=comparisons[label+'-vs-X']['capeval'];r=dict(old['arms'][label]);r.update(capeval_vs_x=c,capeval_gate=all(c[n]['ci95'][1]>=0 for n in ('C','P')),capeval={n:next(x for x in rows if x['label']==label)['recomputed'][n]['mean_over_passes'] for n in ('C','P')})
 r['passes_all_primary_gates']=r['quality_gate'] and r['compute_gate'] and r['capeval_gate'];r['final_verdict']='passes all primary gates' if r['passes_all_primary_gates'] else 'fails pre-registered primary gate';results[label]=r
result=stats.compare(E/(labels['P5']+'-s42'),E/(labels['P5h']+'-s42'));assert result['capeval']['passes']==[3,3]
(F/'P5h-vs-P5.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
all_fail=not any(r['passes_all_primary_gates'] for r in results.values())
assert all(r['compute_gate'] for r in results.values())
report=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='passed',stage='final primary metrics; milestone closeout still pending',head=head,judge_audit=rows,arms=results,all_primary_gates_failed=all_fail,recipe_selected=None,decision='All four reach keep <= 0.5, but all lose CAPEval coverage and precision against X-dist. P5h passes NLL and keep yet fails CAPEval. The pre-registered rule calls for a captain decision on different allocation or parking the compute gate; no new arm or seed is authorized.' if all_fail else 'See pre-registered gate results.',bootstrap_draws=10000,bootstrap_seed=20261014,scientific_acceptance=False,remaining='P8/P5h existing milestone jobs, milestone collection/audit, complete final report; no follow-on experiments',sources={'judge_collection':sha(J/'collection.json'),'base_collection':sha(B/'collection-recovery.json'),'reference_validation':sha(refs/'reference-validation.json'),'prejudge_validation':sha(D/'compare-prejudge-a03/validation.json'),'eval_stats.py':sha(R/'devtools/eval_stats.py')},caveat='Paired image and judge-pass intervals do not include training-seed variation.')
(F/'validation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps({'status':'passed','judge_images_per_pass':300,'judge_passes':12,'arms':{k:{n:v[n] for n in ('inference_keep','nll_vs_x','capeval_vs_x','quality_gate','compute_gate','capeval_gate','passes_all_primary_gates')} for k,v in results.items()},'decision':report['decision']}))
