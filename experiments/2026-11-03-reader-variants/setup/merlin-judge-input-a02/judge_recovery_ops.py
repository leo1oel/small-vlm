"""CPU-only recovery of a diagnosed judge input-manifest omission."""
from pathlib import Path
from closeout_ops import read,sha,validate as validate_base,caption_dependency
OFFICIAL='4097b9c8f246609b426f14791caf9f74e7e44657'
REQUIRED=['capeval/score/prepare.py','capeval/score/evaluate.py','capeval/score/io.py',
          'capeval/metrics/aggregate.py','capeval/metrics/report.py',
          'data/gt_caption.jsonl','data/checklist.jsonl']
def validate(c,setup,fresh=False):
    setup=Path(setup)
    assert c['kind']=='judge' and c['gpus']==0
    validate_base(c,setup,fresh=fresh)
    assert sha(c['original_config'])==c['original_config_sha256']
    old=read(c['original_config'])
    assert all(c[k]==old[k] for k in ['pr','head','arm','step','scientific_base','repo',
        'code_sources','captions','caption_gate','caption_completion','eval_workers',
        'judge_workers','judge_passes','max_new_tokens','checkpoint_manifests'])
    assert c['control']!=old['control'] and c['output']!=old['output']
    completion=Path(old['control'])/'worker/completion.json'
    assert sha(completion)==c['original_completion_sha256']
    done=read(completion)
    assert done['status']=='failed' and done['exit_code']==2 and done['child_exit_code']==1
    assert done['phase']=='judge' and done['head']==c['head']
    # This recovery is only for the diagnosed pre-import failure, never a replay
    # over an existing partial judge pass. API-error recovery needs its own audit.
    assert not any(p.is_file() for p in Path(old['output']).rglob('*'))
    manifest=read(setup/'benchmark-manifest.json')
    assert sha(setup/'benchmark-manifest.json')==c['benchmark_manifest_sha256']
    assert manifest['official_commit']==OFFICIAL and len(manifest['files'])==347
    assert manifest['bytes']==sum(f['bytes'] for f in manifest['files'])==125181180
    names={f['relative'] for f in manifest['files']}
    assert all('benchmarks/CAPEval/'+n in names for n in REQUIRED)
    assert caption_dependency(c)==c['caption_bindings']
    return True
