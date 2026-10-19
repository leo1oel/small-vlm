"""Once-only PR50 x-dist/s42 terminal verification, original collect and Azure return."""
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

BASE = Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai')
ROOT = BASE / 'small-vlm-seed'
ID = '2026-10-14-p1a-e11-factorial-0p6b'
FROZEN = 'f312b0d3cb4d1d304d0446a31b7d0443719c0906'
CORE = '0b42da3877cccc7e6d3770793d2fc101b8dbf217'
SOURCE = BASE / 'small-vlm-launch-pr50-a03'
REPO = BASE / 'small-vlm-results-pr50-x-dist-s42-a01'
SETUP = ROOT / 'setup' / ID / 'a03'
WORKER = SETUP / 'identity-smoke-x-dist-s42-a03/worker'
RUN = ROOT / 'runs' / ID / 'x-dist/0.6b/s42/cosine'
OUT = SETUP / 'closeout-x-dist-s42-a01'
NAME = 'x-dist-s42'
STEPS = (1000, 2500, 5000, 10000, 22667)
COMPLETION_SHA = 'ca9f78e40cf292160a7d0b689be283327fd5c4b6d458b7d29e98d59bd784d1c2'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def read(path): return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def stopped():
    assert not any(p.exists() for p in (ROOT/'setup/STOP', SETUP.parent/'STOP', SETUP/'STOP', WORKER.parent/'STOP', OUT/'STOP')), 'STOP requested'


def source_check():
    git = ['git', '-C', str(SOURCE)]
    assert subprocess.check_output(git + ['rev-parse','HEAD'], text=True, timeout=60).strip() == FROZEN
    assert not subprocess.check_output(git + ['status','--porcelain','--untracked-files=all'], text=True, timeout=60).strip()
    subprocess.run(git + ['diff','--exit-code','--quiet', CORE,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md'], check=True, timeout=60)


def validate():
    stopped(); source_check()
    assert not OUT.exists() and not REPO.exists(), 'closeout already claimed'
    assert sha(SETUP/'prelaunch-gate.json') == 'ef757bc4fe377df21f649fc8c294fc07085faa63cece76fbe9c4d4effbb7072e'
    assert sha(WORKER.parent/'submission.json') == '3b8a6e372b43f2a33a2137761c3a7ae25635e6caee9611e697de0bd1004773be'
    assert sha(WORKER/'completion.json') == COMPLETION_SHA
    c = read(WORKER/'completion.json')
    assert c['status'] == c['phase'] == 'completed' and c['exit_code'] == c['child_exit_code'] == 0
    assert c['job_id'] == '69f17e0385cc6aec' and c['approved_core'] == CORE and c['launch_commit'] == FROZEN
    assert (c['arm'], c['seed']) == ('x-dist',42)
    for n, expected in c['artifact_sha256'].items():
        assert not Path(n).is_absolute() and '..' not in Path(n).parts and not n.endswith('.private.log')
        assert sha(WORKER/n) == expected
    assert max(int(p.name.split('-')[1]) for p in RUN.glob('checkpoint-*') if p.is_dir() and p.name.split('-')[1].isdigit()) == 22667
    for s in STEPS:
        cp=RUN/f'checkpoint-{s}'
        assert read(cp/'checkpoint_complete.json') == {'global_step':s,'world_size':4}
        assert read(cp/'trainer_state.json')['global_step'] == s
        assert all((cp/n).is_file() and (cp/n).stat().st_size > 0 for n in ['optimizer.pt','scheduler.pt','training_args.bin']+[f'energon_state_rank{i}.pt' for i in range(4)]+[f'rng_state_{i}.pth' for i in range(4)])
    precision=read(RUN/'precision-contract.json')
    assert precision['master_weights']=='fp32 parameters' and precision['compute']=='bf16 autocast'
    assert set(precision['trainable_elements_by_dtype']) == {'torch.float32'}
    s=read(RUN/'checkpoint-22667/trainer_state.json')
    rows=[r for r in s['log_history'] if 'loss' in r]
    assert [r['step'] for r in rows]==list(range(1,22668))
    assert all(math.isfinite(r[k]) for r in rows for k in ('loss','grad_norm'))
    token=ROOT/'private/runners-token'
    assert token.is_file() and token.stat().st_mode & 0o777 == 0o600
    return {'completion_sha256':COMPLETION_SHA,'artifact_sha256':c['artifact_sha256'], 'precision':precision,
            'loss_rows':len(rows),'first':rows[0],'last':rows[-1], 'global_step':s['global_step'],
            'finite_loss_grad':True,'steps_once_in_order':True,'world_size':4}


def main():
    os.umask(0o077)
    validation=validate()
    OUT.mkdir()
    write(OUT/'start.json',{'started_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'source_checkout':str(SOURCE),'results_checkout':str(REPO),'launch_commit':FROZEN,
        'completion_sha256':COMPLETION_SHA,'job_id':'69f17e0385cc6aec',
        'native_terminal_observed':{'at':'2026-10-16T21:17:13.662330+00:00','status':4,'arnold_trial_status':'finished','arnold_trial_id':'303739063'}})
    commands=[]
    env={**os.environ,'VLM_CLUSTER':'merlin','VLM_RUNNER':'seed','REPO':str(REPO),
         'VLM_OP':str(ROOT/'runtime/op-2.41.0'),'VLM_OP_TOKEN_FILE':str(ROOT/'private/runners-token'),
         'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(REPO/'src')+':'+str(REPO/'devtools')}
    def run(label,command,timeout):
        stopped(); began=time.time()
        print(json.dumps({'phase':label,'status':'started','at_epoch':began}),flush=True)
        with (OUT/(label+'.private.log')).open('x') as log:
            r=subprocess.run(command,cwd=REPO if REPO.exists() else BASE,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
        row={'label':label,'command':command,'exit_code':r.returncode,'seconds':time.time()-began}
        commands.append(row); assert r.returncode==0,label+' failed'
        write(OUT/(label+'.completed.json'),row)
        print(json.dumps({'phase':label,'status':'completed','seconds':row['seconds']}),flush=True)
    try:
        run('clone',['git','clone','--no-hardlinks','--no-checkout',str(SOURCE),str(REPO)],120)
        run('checkout',['git','checkout','--detach',FROZEN],600)
        (REPO/'.venv').symlink_to('/tmp/small-vlm-seed-runtime/venvs/small-vlm')
        # Import the original selection predicate, including training_args.bin.
        sys.path.insert(0,str(REPO/'devtools'))
        from checkpoint_return import files_to_upload, spec_request, blob_prefix
        assert spec_request(REPO,ID)==([1000,2500,5000,10000],False)
        inventory={}
        for step in STEPS:
            stopped(); cp=RUN/f'checkpoint-{step}'; entries={}
            for p in files_to_upload(cp,False):
                before=p.stat(); digest=sha(p); after=p.stat()
                assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'checkpoint changed while hashing'
                entries[p.name]={'sha256':digest,'bytes':after.st_size,'mtime_ns':after.st_mtime_ns}
            inventory[cp.name]=entries
        validation.update(status='passed',validated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            launch_commit=FROZEN,approved_core=CORE,run=str(RUN),job_id='69f17e0385cc6aec',
            optimizer_returned=False,checkpoint_inventory=inventory,
            full_state_presence_verified=True,full_state_bytes_hashed=False,
            files=sum(len(v) for v in inventory.values()),bytes=sum(f['bytes'] for v in inventory.values() for f in v.values()))
        source_check()
        write(OUT/'training-verification.json',validation)
        print(json.dumps({'phase':'training-verification','status':'passed','sha256':sha(OUT/'training-verification.json'),'files':validation['files'],'bytes':validation['bytes']}),flush=True)
        uv=['/home/tiger/.local/bin/uv','run','--no-sync','python']
        run('collect',uv+['devtools/experiments.py','collect',ID,NAME,str(RUN),'--into','train'],300)
        dest=REPO/'experiments'/ID/'results'/NAME
        # Store full precision source data; deterministic gzip avoids altering numeric values.
        import gzip
        target=dest/'checkpoint-metadata'; target.mkdir()
        for step in STEPS:
            cp=RUN/f'checkpoint-{step}'; p=target/cp.name; p.mkdir()
            (p/'checkpoint_complete.json').write_bytes((cp/'checkpoint_complete.json').read_bytes())
            (p/'trainer_state.json.gz').write_bytes(gzip.compress((cp/'trainer_state.json').read_bytes(),mtime=0))
        (dest/'precision-contract.json').write_bytes((RUN/'precision-contract.json').read_bytes())
        args=uv+['devtools/checkpoint_return.py','upload',ID,NAME,str(RUN)]
        run('return',['bash','-c','source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN && exec '+shlex.join(args)],14400)
        record=read(dest/'checkpoints.json')
        assert record['runner']=='seed' and record['experiment']==ID and record['run']==NAME
        assert set(record['checkpoints'])==set(inventory)
        for cpname,expected in inventory.items():
            actual=record['checkpoints'][cpname]
            assert actual['optimizer'] is False and set(actual['files'])==set(expected)
            for n,v in expected.items():
                a=actual['files'][n]; st=(RUN/cpname/n).stat()
                assert a['sha256']==v['sha256'] and a['bytes']==v['bytes']==st.st_size and st.st_mtime_ns==v['mtime_ns']
                assert a['blob']==blob_prefix('seed',ID,NAME)+'/'+cpname+'/'+n
        returned={'record_sha256':sha(dest/'checkpoints.json'),'files':validation['files'],'bytes':validation['bytes'],'all_original_azure_readbacks_verified':True}
        write(OUT/'return-verified.json',returned)
        write(OUT/'completion.json',{'status':'passed','exit_code':0,'ended_epoch':time.time(),'commands':commands,
            'training_verification_sha256':sha(OUT/'training-verification.json'),'collect_manifest_sha256':sha(dest/'train/collected.json'),'returned':returned})
        print(json.dumps({'status':'passed','completion_sha256':sha(OUT/'completion.json')}),flush=True)
    except Exception as error:
        write(OUT/'completion.json',{'status':'failed','exit_code':1,'ended_epoch':time.time(),'commands':commands,'error_class':type(error).__name__})
        raise SystemExit('closeout failed: '+type(error).__name__) from None


if __name__=='__main__':
    if sys.argv[1:]==['--validate']:
        validate(); print(json.dumps({'status':'passed','mode':'read_only_validation'}))
    elif not sys.argv[1:]: main()
    else: raise SystemExit('unsupported arguments')
