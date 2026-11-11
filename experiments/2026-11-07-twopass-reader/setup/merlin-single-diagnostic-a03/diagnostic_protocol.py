"""Match the approved Tier-A COCO protocol; never claim proven disjointness."""
import hashlib
import json
from pathlib import Path

MANIFEST_SHA = 'd3acf996ed2605af17bb7eedef5ef2c61d4fee320694c7a0b36cdbdde6344b67'
MANIFEST_BYTES = 763336
SCORER_SHA = '9877ab0d69f8b2d850c847c303112885c09cc67e603b9a86de620e825a7ee3ba'
ENTRY_SHA = 'a52a8487d374d89c4ca2ee99dbe9b617b3077e9bd623c677faa31975bd24c45b'
ROOT = '/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed'
OLD = ROOT + '/setup/2026-11-07-twopass-reader/a08-eval/jobs/eval-n-twopass-single-diagnostic-22667-a02/worker/'
PROOF = {OLD+'completion.json': '75339e5ecfcf8878ce601fe7a44feb0850d57bef1fc0d9f3c47fe7f906c7f869',
         OLD+'scoring-exceptions.jsonl': '2030b75c201acb67a60e054636c14ad93772f299c38250bf0b1b2d2f524139fd'}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prior_failure(done, errors):
    assert done['head']=='16c9545e2cf2d8aaddb06c108df1efe47bf97608'
    assert (done['status'],done['phase'],done['exit_code'],done['child_exit_code'],done['arm']) == ('failed','single-coco1000',2,1,'n-twopass')
    assert len(errors)==1 and errors[0]['error_class']=='RuntimeError'
    assert errors[0]['frames'][-1]==dict(file='paper_heldout_score.py',line=151,function='main')

def metadata(value):
    assert value['caption_train_exclusion_proven'] is False
    assert value['overlap_audit']['status']=='UNPROVEN'

def result(value):
    metadata(value)
    assert value['manifest_sha256']==MANIFEST_SHA

def config(c, package):
    assert c['profile']=='single-diagnostic' and c['self_distill_path']=='single' and c['step']==22667
    assert c['single_diagnostic_protocol']=='tier-a-coco-validation-v1'
    assert c['protocol_evidence']==PROOF
    assert c['code_sources']['devtools/paper_heldout_score.py']==SCORER_SHA
    assert c['code_sources']['devtools/paper_heldout_eval.slurm']==ENTRY_SHA
    rows=json.loads((Path(package)/'models-eval-inputs.json').read_text())['files']
    row=next(r for r in rows if r['relative']=='benchmarks/paper-heldout-20261002-coco-val1000/manifest.json')
    assert row['bytes']==MANIFEST_BYTES and row['sha256']==MANIFEST_SHA
    for path,digest in PROOF.items(): assert sha(path)==digest
    prior_failure(json.loads(Path(OLD+'completion.json').read_text()),
                  [json.loads(line) for line in Path(OLD+'scoring-exceptions.jsonl').read_text().splitlines() if line])

def local_manifest(path):
    p=Path(path)
    assert p.stat().st_size==MANIFEST_BYTES and sha(p)==MANIFEST_SHA
    value=json.loads(p.read_text());metadata(value)
    assert len(value['samples'])==len({r['key'] for r in value['samples']})==1000
    return dict(status='passed',manifest_sha256=MANIFEST_SHA,manifest_bytes=MANIFEST_BYTES,
                caption_train_exclusion_proven=False,overlap_status='UNPROVEN',images=1000,
                allow_unverified_overlap=True,protocol='approved Tier-A COCO validation',
                scientific_acceptance=False)
