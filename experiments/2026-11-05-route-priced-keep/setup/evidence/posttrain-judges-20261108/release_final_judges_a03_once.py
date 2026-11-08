"""Release four eligible prescribed CPU judges once each, using prepared frozen package."""
import datetime
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

D=Path(__file__).parent;repo=D/'pr-95';HEAD='419d042f66a2e0538ebfd07ad592edc47855dee6'
feedback=json.loads((D/'feedback-judges-release-pr95-20261108T090930Z.json').read_text())
def api(path,pages=False):
    p=subprocess.run(['gh','api']+(['--paginate','--slurp'] if pages else [])+['repos/leo1oel/small-vlm/'+path],cwd=repo,capture_output=True,text=True,timeout=90)
    assert p.returncode==0,(path,p.returncode)
    d=json.loads(p.stdout);return [x for page in d for x in page] if pages else d
fresh={'pr':api('pulls/95'),'comments':api('issues/95/comments',True),'reviews':api('pulls/95/reviews',True),'reviewcomments':api('pulls/95/comments',True)}
sig=lambda a:[(x['id'],x.get('body'),x.get('updated_at'),x.get('state')) for x in a]
for key in ['comments','reviews','reviewcomments']:assert sig(fresh[key])==sig(feedback[key]),'Read new feedback first'
assert fresh['pr']['head']['sha']==HEAD and 'exp:approved' in [x['name'] for x in fresh['pr']['labels']]
(D/'feedback-at-final-judge-release.json').write_text(json.dumps(fresh,indent=2)+'\n')
arms=['x-route-priced-l009','x-route-priced-l015','x-route-priced-l024','x-route-priced-l015-held']
setup=Path(json.loads((D/'final-judge-a03-deployment.json').read_text())['setup'])
out=D/'final-judge-a03-submissions.json';assert not out.exists()
rows=[]
for arm in arms:
    audit=json.loads((D/'collected-posttrain-a03/cpu-audit'/('eval-'+arm+'-final-a02-22667-audit.json')).read_text())
    assert audit['status']=='passed' and audit['head']==HEAD and audit['step']==22667 and audit['caption_count']==300
    for f in audit['files']:
        b=Path(f['path']).read_bytes();assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256']
    invoked=D/('final-judge-a03-'+arm+'-submit.invoked')
    assert not invoked.exists() and not (D/('prepare-final-judge-a03-'+arm+'.invoked')).exists()
    subprocess.run(['python3',str(D/'prepare_final_judge_a03_once.py'),arm],cwd=D,check=True,timeout=210)
    stem='judge-'+arm+'-a03';cp=D/'final-judge-package-a03/configs'/(stem+'.json')
    mp=D/'final-judge-package-a03/manifests'/(stem+'.yaml')
    hashes=dict(config_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())
    with invoked.open('x') as f:json.dump(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),**hashes),f)
    command=shlex.join(['python3',str(setup/'submit.py'),str(setup/'configs'/(stem+'.json'))])
    try:
        q=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','63662',command],capture_output=True,text=True,timeout=210)
    except BaseException as e:
        (D/(stem+'-submission-unknown.json')).write_text(json.dumps(dict(error_class=type(e).__name__)))
        raise RuntimeError('Reconcile remote receipt before any replay') from None
    transport=dict(exit_code=q.returncode,stdout_sha256=hashlib.sha256(q.stdout.encode()).hexdigest(),stderr_sha256=hashlib.sha256(q.stderr.encode()).hexdigest())
    (D/(stem+'-submission-transport.json')).write_text(json.dumps(transport,indent=2)+'\n')
    assert q.returncode==0,'Reconcile remote receipt before any replay'
    receipt=json.loads(q.stdout)
    assert all(receipt[k]==h for k,h in hashes.items()) and receipt['head']==HEAD and receipt['arm']==arm+'-s42' and receipt['gpus']==0
    row=dict(status='submitted',stem=stem,arm=arm,receipt=receipt);rows.append(row)
    (D/(stem+'-submission.json')).write_text(json.dumps(row,indent=2)+'\n')
    out.write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(row),flush=True)
