"""Read public receipts only; reserve a fresh NAS pool before one-shot submission.

The finite scope is the two current experiment roots and current HF delivery.
Queued or unknown submissions reserve their full pool. After the verified HF
local-staging milestone, up to two eight-reader preparation pools fit the
coordinator allocation of sixteen total readers. Four plus eight stays twelve;
a third bulk pool is never permitted. This is not a scheduler,
monitor, secret reader, process poller or worker mutation.
"""
from pathlib import Path
import datetime
import hashlib
import json
import re

EXPERIMENTS=('2026-11-07-twopass-reader','2026-11-07-thesis-controls')
CHECKPOINT_FILES={'checkpoint_complete.json','config.json','generation_config.json','model.safetensors',
                 'processor_config.json','preprocessor_config.json','tokenizer.json','tokenizer_config.json',
                 'trainer_state.json','chat_template.jinja'}

def read(path,proofs):
    b=path.read_bytes();assert len(b)<64*1024*1024
    proofs[str(path)]=hashlib.sha256(b).hexdigest()
    return [json.loads(v) for v in b.splitlines() if v] if path.suffix=='.jsonl' else json.loads(b)

def azure_local_proof(control,proofs):
    """Bind all local return bytes/SHA and strict identities to the frozen input manifests."""
    setup=control.parent.parent;config_path=setup/'configs'/(control.name+'.json')
    staged_path=control/'worker/staged-checkpoints.json'
    if not config_path.exists() or not staged_path.exists():return False
    config=read(config_path,proofs);staged=read(staged_path,proofs)
    assert config['control']==str(control) and config['experiment'] in EXPERIMENTS
    assert config['kind']=='checkpoint-return' and config['optimizer'] is False
    steps=[1000,2500,5000,10000,22667]
    assert config['steps']==steps and set(staged)=={str(step) for step in steps}
    assert [entry['step'] for entry in config['checkpoints']]==steps
    for entry in config['checkpoints']:
        path=setup/entry['manifest'];manifest=read(path,proofs)
        assert proofs[str(path)]==entry['manifest_sha256']
        ready=staged[str(entry['step'])]
        assert ready['status']=='passed' and ready['full_sha256_verified'] is True
        assert ready['manifest_sha256']==entry['manifest_sha256'] and ready['source']==manifest['checkpoint']
        assert ready['local_root']=='/tmp/small-vlm-checkpoints/'+entry['manifest_sha256']
        expected={f['name']:f for f in manifest['files']}
        assert len(manifest['files'])==len(ready['files'])==10
        assert set(expected)=={f['name'] for f in ready['files']}==CHECKPOINT_FILES
        assert ready['bytes']==sum(f['bytes'] for f in manifest['files'])
        fs=ready['filesystem']
        assert fs['fstype'].lower() not in ('tmpfs','ramfs','nfs','nfs4','cifs','smb3','fuse','fuse.blobfuse','virtio_pfs_010309') and ':' not in fs['source']
        for f in ready['files']:
            wanted=expected[f['name']]
            assert f['bytes']==wanted['bytes'] and re.fullmatch('[0-9a-f]{64}',f['sha256'])
            assert len(f['source_stat'])==len(f['local_stat'])==6
            assert all(isinstance(x,int) for x in f['source_stat']+f['local_stat'])
            assert f['source_stat'][1:]==wanted['identity'] and f['local_stat'][2]==f['bytes']
            assert f['local_stat'][5]&0o777==0o444
            if wanted.get('sha256'):assert f['sha256']==wanted['sha256']
    return True

def controller_streams(control,proofs):
    work=control/'worker'
    for p in (work/'completion.json',control/'completion.json'):
        if p.exists():
            done=read(p,proofs)
            if done.get('status') in ('passed','failed') and done.get('exit_code') is not None:return 0,'worker-terminal'
    receipt=control/'submission.json'
    if not receipt.exists():return 8,'unknown-submission-reserved'
    job=read(receipt,proofs);kind=job.get('kind');arm=job.get('arm')
    phasefile=work/'phases.jsonl'
    if not phasefile.exists():return 8,'queued-or-not-started-reserved'
    events=read(phasefile,proofs)
    started={e.get('phase') for e in events if e.get('event')=='start'}
    # These approved workers finish all NAS source copies before this phase.
    if kind in ('smoke','train') and 'train-'+str(arm) in started:return 0,'training-started-after-preparation'
    if kind in ('smoke-evaluation','posttrain-eval','comparator') and any(p in started for p in ('tier-a-scores','tier-a-milestone','single-coco1000')):return 0,'local-evaluation-started'
    if kind in ('smoke-judge','tier-a-judge') and 'judge' in started:return 0,'local-judge-started'
    if kind=='compare' and 'compare' in started:
        marker=work/'inputs-verified.json'
        completed=any(e.get('phase')=='evaluation-files' and e.get('event')=='exit' and e.get('exit_code')==0 for e in events)
        if marker.exists() and completed:
            ready=read(marker,proofs);assert ready['status']=='passed' and ready['files']
            assert all(isinstance(f['bytes'],int) and f['bytes']>=0 and re.fullmatch('[0-9a-f]{64}',f['sha256']) for f in ready['files'])
            fs=ready['filesystem'];assert fs['fstype'].lower() not in ('tmpfs','ramfs','nfs','nfs4','cifs','fuse','fuse.blobfuse','virtio_pfs_010309') and ':' not in fs['source']
            return 0,'verified-local-comparison-started'
    if 'inference-cost' in started:return 0,'local-inference-cost-started'
    if 'azure-return' in started and azure_local_proof(control,proofs):return 0,'full-SHA-local-checkpoints-azure-upload-started'
    return 8,'preparation-reserved'

def audit(root,new_streams=8):
    root=Path(root);assert new_streams in (4,8)
    proofs={};rows=[]
    for experiment in EXPERIMENTS:
        base=root/'setup'/experiment
        for control in sorted(base.glob('*/jobs/*')):
            if not control.is_dir():continue
            if not any((control/n).exists() for n in ('submit-invoked.json','submission.json','submission-unknown.json')):continue
            streams,reason=controller_streams(control,proofs)
            rows.append(dict(control=str(control),reserved_source_streams=streams,reason=reason))
    delivery=root/'setup/hf-delivery-20261108'
    model=delivery/'a06/jobs/upload-models-a06'
    if model.exists():
        if (model/'completion.json').exists():
            done=read(model/'completion.json',proofs);assert done.get('status') in ('passed','failed');streams=0;reason='worker-terminal'
        elif (model/'nas-staging-complete.json').exists():
            ready=read(model/'nas-staging-complete.json',proofs)
            assert ready['status']=='passed' and ready['full_sha256_verified'] is True and ready['nas_source_payload_reads_finished'] is True and ready['subsequent_source_access']=='stat only' and ready['nas_streams']==4
            assert ready['strict_identity_reuse'] is True and len(ready['batches'])==16 and ready['bytes']==61397566567 and ready['files']==160
            streams=0;reason='all-model-inputs-local-full-SHA'
        else:streams=4;reason='model-NAS-prestage-reserved'
        rows.append(dict(control=str(model),reserved_source_streams=streams,reason=reason))
    for attempt,maximum in [('a01',8),('a02',4)]:
        resume=delivery/('resume-'+attempt)/'jobs'/('package-resume-'+attempt)
        if resume.exists():
            terminal=next((p for p in (resume/'worker/completion.json',resume/'completion.json') if p.exists()),None)
            if terminal:
                done=read(terminal,proofs);assert done.get('status') in ('passed','failed');streams=0;reason='worker-terminal'
            else:streams=maximum;reason='resume-packaging-reserved'
            rows.append(dict(control=str(resume),reserved_source_streams=streams,reason=reason))
    for relative in ('resume-upload-a01/jobs/upload-resume-a01',
                     'resume-upload-project-a02/jobs/upload-resume-project-a02'):
        upload=delivery/relative
        if upload.exists():
            terminal=upload/'completion.json'
            if terminal.exists():
                done=read(terminal,proofs);assert done.get('status') in ('passed','failed');streams=0;reason='worker-terminal'
            else:streams=4;reason='resume-upload-source-preparation-reserved'
            rows.append(dict(control=str(upload),reserved_source_streams=streams,reason=reason))
    reserved=sum(r['reserved_source_streams'] for r in rows)
    pools=sum(r['reserved_source_streams']>0 for r in rows)
    return dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='passed' if reserved+new_streams<=16 and pools<2 else 'waiting-for-existing-preparation',new_source_streams=new_streams,existing_reserved_source_streams=reserved,total_source_streams=reserved+new_streams,limit=16,source_pools_after_submission=pools+1,third_bulk_preparation_allowed=False,controllers=rows,public_receipt_sha256=proofs,native_queries=0,worker_mutations=0)

if __name__=='__main__':
    import sys
    result=audit(sys.argv[1],int(sys.argv[2]));print(json.dumps(result));raise SystemExit(0 if result['status']=='passed' else 3)
