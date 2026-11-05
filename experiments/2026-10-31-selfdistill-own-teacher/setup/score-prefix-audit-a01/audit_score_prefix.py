"""Accept only completed COCO/ReCap prefixes and diagnose the missing input mapping.

No private-log reads, model imports, scheduler calls or rescoring.
"""
import datetime,hashlib,json,subprocess,sys
from pathlib import Path
config=Path(sys.argv[1]);setup=config.parent.parent;sys.path.insert(0,str(setup))
from closeout_ops import read,sha,create,validate,score_gate,finite
c=read(config);assert c['kind']=='scores';validate(c,setup);w=Path(c['control'])/'worker';out=Path(c['output']);done=read(w/'completion.json')
assert done['status']=='failed' and done['head']==c['head'] and done['error_class']=='RuntimeError' and done['phase']=='scores' and done['child_exit_code']==1
phases=[json.loads(l) for l in (w/'phases.jsonl').read_text().splitlines()];assert phases[-1]['phase']=='scores' and phases[-1]['event']=='exit' and phases[-1]['exit_code']==1
cache=read(w/'checkpoint-cache.json');assert cache['status']=='passed' and cache['full_sha256_verified'] and cache['manifest_sha256']==sha(setup/c['checkpoint_manifests'][0]);cp=cache['local_root']
timings=[l.split('\t') for l in (out/'timings-scores.tsv').read_text().splitlines()];assert [r[0] for r in timings]==['coco1000','recap256'] and all(int(r[1])>0 for r in timings)
assert (out/'likelihood').is_dir() and not list((out/'likelihood').rglob('*.json*')) and not (out/'geometry.json').exists() and not (out/'centroid_probe.json').exists()
refrepo=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-pr94-metrics-a01');reference=refrepo/'experiments/2026-10-24-route-selfdistill/results/x-dist-s42/coco1000.json.gz';digest='d61ff5def3a7e50a177e5068d31e39b68e9feec426ad05e1f89dfacfa06e848c'
assert subprocess.check_output(['git','-C',str(refrepo),'rev-parse','HEAD'],text=True).strip()=='1e20ab67c581d1ef1b8d8abe9deef7ed971559e1' and sha(reference)==digest
coco=score_gate(out/'coco1000.json',cp,refrepo,'single')
recap=[json.loads(l) for l in (out/'recap256.jsonl').read_text().splitlines()];finite(recap);header=read(out/'recap256.header.json');finite(header);assert header['checkpoint']==cp and header['dtype']=='fp32' and set(['image','text_only','gray','shuffled'])<=set(header['conditions'])
allinputs=read(setup/'all-inputs.json');local=read(setup/'models-eval-inputs.json');shared=Path(c['shared_root']);assert sha(shared/'completion.json')==c['shared_receipt_sha256']
def verified_manifest(rel):
 f=next(x for x in allinputs['files'] if x['relative']==rel);p=shared/rel;assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256'];return f,read(p)
f,rm=verified_manifest('benchmarks/evalset-recap256/manifest.json');assert len(recap)==len({x['key'] for x in recap})==256 and {x['key'] for x in recap}=={x['key'] for x in rm['samples']}
missing=[]
for name in ['pope-statements','sugarcrepe']:
 rel='benchmarks/'+name+'/manifest.json';assert not any(x['relative']==rel for x in local['files']);f,manifest=verified_manifest(rel);missing.append(dict(relative=rel,shared_path=str(shared/rel),sha256=f['sha256'],bytes=f['bytes'],samples=len(manifest['samples']),absent_from_local_cache_manifest=True))
files=[]
for n in ['coco1000.json','recap256.jsonl','recap256.header.json','timings-scores.tsv']:
 p=out/n;files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
receipt=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='passed',accepted_scope='COCO-1000 and ReCap-256 only',head=c['head'],arm=c['arm'],step=22667,kind='score-prefix',original_completion_sha256=sha(w/'completion.json'),original_config_sha256=sha(config),original_completion_preserved=True,audit_source_sha256=sha(__file__),coco1000=coco,recap256=256,files=files,diagnosis=dict(configuration_defect='likelihood default benchmark root omits POPE and SugarCrepe; verified shared copies were not selected',private_exception_unobserved=True,timings_completed=['coco1000','recap256'],missing_inputs=missing),new_gpu_work=False)
create(w/'score-prefix-gate.json',receipt);print(json.dumps(dict(status='passed',arm=c['arm'],gate=str(w/'score-prefix-gate.json'),sha256=sha(w/'score-prefix-gate.json'),receipt=receipt)))
