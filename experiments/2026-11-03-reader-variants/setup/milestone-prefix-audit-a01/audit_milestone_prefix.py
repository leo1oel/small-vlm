"""Accept only completed COCO/ReCap prefixes and diagnose the missing input mapping.

No private-log reads, model imports, scheduler calls or rescoring.
"""
import datetime,hashlib,json,subprocess,sys
from pathlib import Path
config=Path(sys.argv[1]);setup=config.parent.parent;sys.path.insert(0,str(setup))
from closeout_ops import read,sha,create,validate,score_gate,finite
c=read(config);assert c['pr']==93 and c['kind']=='milestone';w=Path(c['control'])/'worker';out=Path(c['output']);done=read(w/'completion.json')
assert done['status']=='failed' and done['head']==c['head'] and done['phase']=='milestone' and done['child_exit_code'] is None
assert any(f['function']=='stop' for f in done['frames'])
stop=read(Path(c['control'])/'STOP');assert stop['proof_sha256']==sha(Path(__file__).parent/'reader-geometry-compatibility-diagnosis.json')
repo=Path(c['repo']);assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==c['head']
assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
for n,h in c['sources'].items():assert sha(setup/n)==h
for n,h in c['code_sources'].items():assert sha(repo/n)==h
assert sha(c['training_completion'])==c['training_completion_sha256'] and read(c['training_completion'])['status']=='passed'
cache=read(w/'checkpoint-cache.json');assert cache['status']=='passed' and cache['full_sha256_verified'] and cache['manifest_sha256']==sha(setup/c['checkpoint_manifests'][0]);cp=cache['local_root']
timings=[l.split('\t') for l in (out/'timings-milestone.tsv').read_text().splitlines()];assert [r[0] for r in timings]==['coco1000','recap256'] and all(int(r[1])>0 for r in timings)
assert not (out/'geometry.json').exists() and not (out/'centroid_probe.json').exists()
refrepo=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-pr94-metrics-a01');reference=refrepo/'experiments/2026-10-24-route-selfdistill/results/x-dist-s42/coco1000.json.gz';digest='d61ff5def3a7e50a177e5068d31e39b68e9feec426ad05e1f89dfacfa06e848c'
assert subprocess.check_output(['git','-C',str(refrepo),'rev-parse','HEAD'],text=True).strip()=='1e20ab67c581d1ef1b8d8abe9deef7ed971559e1' and sha(reference)==digest
coco=score_gate(out/'coco1000.json',cp,refrepo,'single')
recap=[json.loads(l) for l in (out/'recap256.jsonl').read_text().splitlines()];finite(recap);header=read(out/'recap256.header.json');finite(header);assert header['checkpoint']==cp and header['dtype']=='fp32' and set(['image','text_only','gray','shuffled'])<=set(header['conditions'])
allinputs=read(setup/'all-inputs.json');local=read(setup/'models-eval-inputs.json');shared=Path(c['shared_root']);assert sha(shared/'completion.json')==c['shared_receipt_sha256']
def verified_manifest(rel):
 f=next(x for x in allinputs['files'] if x['relative']==rel);p=shared/rel;assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256'];return f,read(p)
f,rm=verified_manifest('benchmarks/evalset-recap256/manifest.json');assert len(recap)==len({x['key'] for x in recap})==256 and {x['key'] for x in recap}=={x['key'] for x in rm['samples']}
files=[]
for n in ['coco1000.json','recap256.jsonl','recap256.header.json','timings-milestone.tsv']:
 p=out/n;files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
receipt=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='passed',accepted_scope='COCO-1000 and ReCap-256 only',head=c['head'],arm=c['arm'],step=c['step'],kind='score-prefix',original_completion_sha256=sha(w/'completion.json'),original_config_sha256=sha(config),original_completion_preserved=True,audit_source_sha256=sha(__file__),coco1000=coco,recap256=256,files=files,diagnosis=dict(capture_rejects_source_separated_config=True,private_exception_unobserved=True,operator_stop_sha256=sha(Path(c['control'])/'STOP'),compatibility_proof_sha256=stop['proof_sha256'],timings_completed=['coco1000','recap256']),new_gpu_work=False)
create(w/'score-prefix-gate.json',receipt);print(json.dumps(dict(status='passed',arm=c['arm'],gate=str(w/'score-prefix-gate.json'),sha256=sha(w/'score-prefix-gate.json'),receipt=receipt)))
