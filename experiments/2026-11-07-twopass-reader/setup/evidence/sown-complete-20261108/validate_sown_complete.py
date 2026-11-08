"""Revalidate collected comparator and judge outputs with the approved scoring readers."""
import hashlib,json,math,os,subprocess,sys
from pathlib import Path
import numpy as np
D=Path(__file__).parent;A=D/'sown-complete-a04';E=A/'outputs';sys.path.insert(0,str(D/'approved/devtools'))
import eval_stats as stats
collection=json.loads((A/'collection.json').read_text());assert collection['status']=='passed'
for r in collection['files']:
 p=(E/r['name']).resolve();assert p.stat().st_size==r['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
for name in ['gpu-completion','judge-completion']:
 d=json.loads((A/'evidence'/(name+'.json')).read_text());assert d['head']=='16c9545e2cf2d8aaddb06c108df1efe47bf97608' and d['status']=='passed' and d['exit_code']==0
c=json.loads((D/'comparator-package-v2/configs/comparator-n-selfdistill-own-s42-twopass-a02.json').read_text());c['eval_dir']=str(E.resolve());(A/'configs').mkdir();(A/'configs/sown.json').write_text(json.dumps(c,indent=2)+'\n');(A/'accepted').symlink_to((D/'comparator-package-v2/accepted').resolve(),target_is_directory=True)
cp=json.loads((A/'evidence/gpu-validation.json').read_text())['checkpoint'];env=dict(os.environ,PYTHONPATH=str(D/'comparator-package-v2')+':'+str(D/'approved/devtools'))
r=subprocess.run([sys.executable,str(D/'comparator-audit-a03/validate_eval_v2.py'),str(A/'configs/sown.json'),cp,str(A/'scoring-validation.json')],env=env,capture_output=True,text=True);assert r.returncode==0,r.stderr
score=json.loads((A/'scoring-validation.json').read_text());assert score['status']=='passed' and score['caption_anchor']['status']=='passed'
cap=json.loads((E/'capeval-captions.json').read_text());assert len(cap)==300
source=Path(collection['source_eval_dir']);model='2026-11-07-twopass-reader-n-selfdistill-own-s42-twopass'
for k in range(1,4):
 J=E/'judge'/('pass-'+str(k));meta=json.loads((J/'judge_metadata.json').read_text());rows=stats.read_jsonl(J/'verdicts.jsonl');errors=json.loads((J/'judge_errors.json').read_text());m=json.loads((J/'metrics.json').read_text())['models'][model]['summary']
 assert meta['num_images']==300 and meta['captions']==str(source/'capeval-captions.json')
 assert len(rows)==300 and {x['image_id'] for x in rows}==set(cap) and all(x['status']=='ok' for x in rows) and errors['failed']==0
 assert sum(x['total1'] for x in rows)==m['total1']==14965 and m['n_images']==300
 assert all(math.isfinite(m[x]) for x in ['C','P'])
passes=stats.load_judge_passes(E/'judge');assert passes['images'].shape==(300,) and passes['counts'].shape==(3,300,3)
assert stats.DRAWS==10000 and stats.SEED==20261014
actual=stats.capeval_summary(passes);tier=json.loads((E/'tier_a.json').read_text());old=json.loads((D/'compare-package/accepted-s-own-tier-a.json').read_text());summary=tier['capeval']
for f in ['C','P','yes_rate']:
 for key in ['mean_over_passes','pass_spread']:
  assert math.isclose(actual[f][key],summary[f][key],rel_tol=0,abs_tol=1e-10)
 for key in ['per_pass','ci95_two_level']:assert np.allclose(actual[f][key],summary[f][key],rtol=0,atol=1e-10)
delta={k:actual[k]['mean_over_passes']-old['capeval'][k]['mean_over_passes'] for k in ['C','P']}
anchor=dict(status='passed' if all(abs(v)<=2.0 for v in delta.values()) else 'miss',tolerance_pp=2.0,differences_pp=delta,reference='SMA-64 Tillicum S-own two-pass',miss_policy='Report; within-Merlin contrasts stand')
report=dict(status='passed',head=c['head'],arm=c['arm'],checkpoint=cp,source_eval_dir=collection['source_eval_dir'],gpu_job='55632b888406b5d7',judge_job='7199fd3d6a9d1db8',images=300,judge_passes=3,items_per_pass=14965,failed_images=0,bootstrap_draws=stats.DRAWS,bootstrap_seed=stats.SEED,capeval=actual,capeval_anchor=anchor,caption_anchor=score['caption_anchor'],scoring_anchor=score['scoring_anchor'],scientific_acceptance=False,meaning='Completed comparator row only; new arms and final paired scientific comparison remain pending')
(A/'completed-comparator-validation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='scoring_anchor'},indent=2))
