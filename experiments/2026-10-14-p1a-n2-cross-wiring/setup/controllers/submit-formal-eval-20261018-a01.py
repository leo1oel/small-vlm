"""One-shot submission of 16 original PR51 GPU evaluations; no train or judge retries."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
sys.dont_write_bytecode = True

REPO = Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-pr51-formal-eval-20261018-a01')
SETUP = REPO/'experiments/2026-10-14-p1a-n2-cross-wiring/setup'
sys.path.insert(0, str(SETUP))
from formal_eval_gate_a01 import BATCH, CORE, frozen, parent, read, sha, stopped


def write(p, v):
    with p.open('x') as f:
        json.dump(v,f,indent=2,sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())


def validate(head):
    review = frozen(REPO, head)
    assert not BATCH.exists(), 'controller already consumed'
    inputs = read(SETUP/'formal-eval-inputs-a01.json')
    assert len(inputs['tasks']) == 16 and len({t['attempt'] for t in inputs['tasks']}) == 16
    assert len({t['output'] for t in inputs['tasks']}) == 16
    for name in inputs['parents']: parent(SETUP, name)
    for t in inputs['tasks']:
        assert not Path(t['output']).exists(), 'evaluation output already exists'
        manifest = SETUP/'manifests-formal-eval-a01'/(t['attempt']+'.yaml')
        assert sha(manifest) == review['manifest_sha256'][manifest.name]
    return inputs, review


def main(head):
    os.umask(0o077); inputs, review = validate(head); BATCH.mkdir()
    write(BATCH/'invoked.json', {'launch_commit':head,'approved_core':CORE,'controller_sha256':sha(__file__),'invoked_epoch':time.time(),'no_auto_retry':True,'count':16})
    receipts = []
    for t in inputs['tasks']:
        stopped(); frozen(REPO, head); parent(SETUP, t['name'])
        assert not Path(t['output']).exists()
        attempt = t['attempt']; dest = BATCH/attempt; dest.mkdir()
        manifest = SETUP/'manifests-formal-eval-a01'/(attempt+'.yaml')
        assert sha(manifest) == review['manifest_sha256'][manifest.name]
        command = ['/usr/local/bin/mlx','job','submitv2','--path',str(manifest)]
        write(dest/'submission-attempt.json', {'attempt':attempt,'launch_commit':head,'approved_core':CORE,'manifest_sha256':sha(manifest),'command':command,'started_epoch':time.time()})
        try:
            r = subprocess.run(command,capture_output=True,text=True,timeout=180)
            with (dest/'submission.private.log').open('x') as f: f.write(r.stdout+r.stderr)
            ids = list(dict.fromkeys(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',r.stdout+r.stderr)))
            rec = {'attempt':attempt,'name':t['name'],'step':t['step'],'part':t['part'],'job_id':ids[0] if len(ids)==1 else None,'launch_commit':head,'approved_core':CORE,'manifest_sha256':sha(manifest),'status':'submitted' if r.returncode==0 and len(ids)==1 else 'failed_or_ambiguous','exit_code':r.returncode,'submitted_epoch':time.time()}
            write(dest/'submission.json', rec)
        except BaseException as e:
            write(dest/'submission-error.json', {'error_class':type(e).__name__,'outcome':'unknown; inspect actual receipt; never invoke controller again'})
            raise SystemExit('submission outcome unknown') from None
        print(json.dumps(rec),flush=True); assert rec['status']=='submitted'; receipts.append(rec)
    write(BATCH/'completion.json', {'status':'submitted','count':16,'submissions':receipts,'ended_epoch':time.time()})


if __name__ == '__main__':
    assert len(sys.argv) in (2,3) and re.fullmatch(r'[0-9a-f]{40}',sys.argv[1])
    if len(sys.argv)==3:
        assert sys.argv[2]=='--validate'; validate(sys.argv[1]); print(json.dumps({'status':'passed','mode':'read_only_unconsumed_source_inputs_manifest_check'}))
    else: main(sys.argv[1])
