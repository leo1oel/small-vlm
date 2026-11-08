"""Revalidate transferred final/milestone outputs and Azure records, using original validators."""
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

D=Path(__file__).parent;A=D/'collected-posttrain-a03';ID='2026-11-05-route-priced-keep'
record=json.loads((A/'collection-recovery.json').read_text());assert record['status']=='passed'
for f in record['files']:
    b=(A/f['name']).read_bytes();assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256']
V=A/'cpu-audit';V.mkdir();view=V/'view';run=view/'runs'/ID;run.mkdir(parents=True)
(run/'eval').symlink_to(A/'outputs/eval',target_is_directory=True)
(run/'probe').symlink_to(A/'outputs/probe',target_is_directory=True)
sys.path.insert(0,str(D/'posttrain-package'))
from validate_eval import validate_probe
sys.path.insert(0,str(D/'return-package-a02'))
from upload_from_cache import verify_return
results=[];returns=[]
observed={x['job_id']:x for x in json.loads((D/'closeout-observations/20261108T090708Z/summary.json').read_text())}
for row in json.loads((D/'posttrain-submissions.json').read_text()):
    jid=row['receipt']['job_id']
    if observed[jid]['completion'] is None:continue
    c=json.loads((D/'posttrain-package/configs'/(row['stem']+'.json')).read_text())
    assert hashlib.sha256((D/'posttrain-package/validate_eval.py').read_bytes()).hexdigest()==c['sources']['validate_eval.py']
    c['root']=str(view)
    for cp in c['checkpoints']:
        cp['eval_dir']=str(run/'eval'/Path(cp['eval_dir']).name)
    if c['profile']=='final':c['probe_output']=str(run/'probe'/Path(c['probe_output']).name)
    cpfile=V/(row['stem']+'.json');cpfile.write_text(json.dumps(c,indent=2)+'\n')
    for cp in c['checkpoints']:
        step=cp['step'];prior=json.loads((A/'evidence'/jid/f'evaluation-{step}-validation.json').read_text())
        dest=V/(row['stem']+'-'+str(step)+'-audit.json')
        q=subprocess.run([sys.executable,str(D/'posttrain-package/validate_eval.py'),str(cpfile),str(step),prior['checkpoint'],str(dest)],capture_output=True,text=True,timeout=120)
        assert q.returncode==0,(row['stem'],step,q.returncode,hashlib.sha256(q.stderr.encode()).hexdigest())
        got=json.loads(dest.read_text())
        for key in ['status','head','arm','profile','step','checkpoint','self_distill_path','coco_images','recap_images','geometry_pairs','centroid_train','centroid_val','likelihood_items','caption_count','caption_token_nll','inference_keep']:
            assert got[key]==prior[key],key
        results.append({k:got[k] for k in ['arm','step','caption_token_nll','inference_keep','coco_images','geometry_pairs']})
        if step==22667:
            probe=validate_probe(c['probe_output'],prior['checkpoint'])
            expected=json.loads((A/'evidence'/jid/'probe-validation.json').read_text());assert probe['sha256']==expected['sha256']
for row in json.loads((D/'return-a02-submissions.json').read_text()):
    c=json.loads((D/'return-package-a02/configs'/(row['stem']+'.json')).read_text());cache={}
    for x in c['checkpoints']:
        p=D/'return-package-a02'/x['manifest'];assert hashlib.sha256(p.read_bytes()).hexdigest()==x['manifest_sha256'];cache[str(x['step'])]=json.loads(p.read_text())
    returned=json.loads((A/'outputs/return'/c['run_name']/'checkpoints.json').read_text())
    verify_return(returned,cache,c)
    returns.append(dict(arm=c['arm'],checkpoints=len(returned['checkpoints']),files=sum(len(v['files']) for v in returned['checkpoints'].values()),bytes=sum(f['bytes'] for v in returned['checkpoints'].values() for f in v['files'].values()),optimizer=False))
report=dict(status='passed',head=record['head'],evals=results,returns=returns,source_collection_sha256=hashlib.sha256((A/'collection-recovery.json').read_bytes()).hexdigest(),validation='Original pinned evaluation and return predicates re-executed on SHA-verified public outputs; local paths used only for audit.',scientific_acceptance=False)
(V/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
