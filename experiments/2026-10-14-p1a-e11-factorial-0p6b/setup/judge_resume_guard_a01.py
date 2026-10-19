"""Copy only pinned public partials and prove that successful judge rows are preserved."""
from pathlib import Path
import hashlib,json

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def records(setup,name):
    index=json.loads((setup/'evidence/judge-two-failures-a01/retained-partials.json').read_text())
    return {str(Path(k.removesuffix('.gz')).relative_to(name)):v for k,v in index['files'].items() if k.startswith(name+'/')}
def inspect_originals(setup,name,captions):
    entries=records(setup,name)
    assert len(entries)==(16 if name=='x-dist-s42' else 2)
    for rel,v in entries.items():
        p=Path(v['source']);assert '.private.' not in str(p) and p.suffix in ('.json','.jsonl')
        assert p.stat().st_size==v['bytes'] and sha(p)==v['sha256']
    counts=[];pending=[]
    for i in range(1,4):
        key=f'pass-{i}/evaluate.jsonl'
        if key not in entries:counts.append(0);pending.append(300);continue
        raw=Path(entries[key]['source']).read_bytes();assert raw.endswith(b'\n')
        rows=[json.loads(l) for l in raw.splitlines() if l.strip()]
        prepared=[json.loads(l) for l in Path(entries[f'pass-{i}/prepared.jsonl']['source']).read_text().splitlines() if l.strip()]
        exp={r['image_id']:r for r in prepared}
        assert len(exp)==300 and set(exp)==set(captions)
        ids=[r['image_id'] for r in rows];assert len(ids)==len(set(ids))
        for r in rows:
            e=exp[r['image_id']]
            assert r['status']=='ok' and r['model_id']==e['model_id'] and r['caption']==e['caption']==captions[r['image_id']]
            assert r['total1']==len(e['checklist_items'])
        counts.append(len(rows));pending.append(300-len(rows))
    assert counts==([300,300,299] if name=='x-dist-s42' else [299,0,0])
    return {'original_rows':counts,'pending_images':pending,'total_pending':sum(pending),'files':entries}
def stage(setup,name,captions,output):
    result=inspect_originals(setup,name,captions)
    output.mkdir()
    for rel,v in result['files'].items():
        dst=output/rel;dst.parent.mkdir(exist_ok=True)
        with dst.open('xb') as f:f.write(Path(v['source']).read_bytes())
        assert dst.stat().st_size==v['bytes'] and sha(dst)==v['sha256']
    return result

def verify_preserved(setup,name,captions,output):
    result=inspect_originals(setup,name,captions)
    for rel,v in result['files'].items():
        dst=output/rel
        if rel.endswith('/evaluate.jsonl'):
            with dst.open('rb') as f:prefix=f.read(v['bytes'])
            assert hashlib.sha256(prefix).hexdigest()==v['sha256']
        else:assert sha(dst)==v['sha256']
    return {'original_files_unchanged':True,'old_rows_byte_prefix_preserved':True,'completed_passes_byte_identical':True,'new_images':result['total_pending']}
