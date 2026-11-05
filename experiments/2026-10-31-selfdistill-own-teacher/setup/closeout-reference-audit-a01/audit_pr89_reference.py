"""Recover only a post-evaluation missing-reference observation failure.

No scoring, model loading, scheduler calls or writes to a frozen launch package.
The original failed completion is preserved. All prescribed output gates rerun.
"""
import datetime,hashlib,json,subprocess,sys
from pathlib import Path
config=Path(sys.argv[1]);setup=config.parent.parent
sys.path.insert(0,str(setup))
from closeout_ops import sha,read,create,validate,evaluation_gate
c=read(config);assert c['pr']==89 and c['kind'] in ['scores','milestone','two-pass'];validate(c,setup)
w=Path(c['control'])/'worker';completion=read(w/'completion.json')
assert completion['head']==c['head'] and completion['status']=='failed' and completion['exit_code']==2
assert completion['error_class']=='FileNotFoundError' and completion['child_exit_code']==0 and completion['phase']==c['kind']
assert any(f['file']=='closeout_ops.py' and f['function']=='score_gate' for f in completion['frames'])
phases=[json.loads(l) for l in (w/'phases.jsonl').read_text().splitlines()]
assert phases[-1]['phase']==c['kind'] and phases[-1]['event']=='exit' and phases[-1]['exit_code']==0
cache=read(w/'checkpoint-cache.json');assert cache['status']=='passed' and cache['full_sha256_verified'] and cache['manifest_sha256']==sha(setup/c['checkpoint_manifests'][0])
refrepo=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-pr94-metrics-a01')
assert subprocess.check_output(['git','-C',str(refrepo),'rev-parse','HEAD'],text=True).strip()=='1e20ab67c581d1ef1b8d8abe9deef7ed971559e1'
rel='experiments/2026-10-24-route-selfdistill/results/x-dist-s42/coco1000.json.gz';ref=refrepo/rel
digest='d61ff5def3a7e50a177e5068d31e39b68e9feec426ad05e1f89dfacfa06e848c'
assert sha(ref)==hashlib.sha256(subprocess.check_output(['git','-C',str(refrepo),'show','HEAD:'+rel])).hexdigest()==digest
# `repo` is used by the output gate only to locate this reference; the completed
# science ran from c['repo'] and validate() above checked that unchanged identity.
gate=evaluation_gate(dict(c,repo=str(refrepo)),cache['local_root'])
gate.update(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),label='post-hoc observation-only reference-path recovery',original_completion_sha256=sha(w/'completion.json'),config_sha256=sha(config),reference_path=str(ref),reference_sha256=digest,audit_source_sha256=sha(__file__),new_gpu_work=False,original_completion_preserved=True)
create(w/'evaluation-gate-recovery.json',gate)
print(json.dumps(dict(status='passed',arm=c['arm'],step=c['step'],kind=c['kind'],gate=str(w/'evaluation-gate-recovery.json'),sha256=sha(w/'evaluation-gate-recovery.json'))),flush=True)
