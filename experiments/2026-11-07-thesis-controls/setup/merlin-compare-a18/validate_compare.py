"""Require all paired items, period-free ImageNet fields and the full decision readout."""
import gzip
import importlib.util
import json
import math
import sys
from pathlib import Path
from contract import ID, LABELS, LABELS66


def load(path):
    path = Path(path); data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def lines(path):
    path = Path(path); data = path.read_bytes()
    if path.suffix == '.gz':
        data = gzip.decompress(data)
    return [json.loads(row) for row in data.splitlines() if row.strip()]


def find(directory, name):
    options = [Path(directory) / name, Path(directory) / (name + '.gz')]
    present = [p for p in options if p.is_file()]
    assert len(present) == 1, 'missing or duplicate compressed/plain metric'
    return present[0]


def finite(value):
    if isinstance(value, float):
        assert math.isfinite(value), 'non-finite metric'
    elif isinstance(value, dict):
        for item in value.values():
            finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            finite(item)


def check_inputs(root):
    from eval_stats import load_judge_passes
    reference = None
    for label in LABELS:
        d = Path(root) / ('eval' if label in LABELS66 else 'eval65') / label
        co = load(find(d, 'coco1000.json')); rec = lines(find(d, 'recap256.jsonl'))
        finite(co); finite(rec); rows = co['rows']
        keys = {'coco': {r['key'] for r in rows}, 'recap': {r['key'] for r in rec}}
        assert len(rows) == len(keys['coco']) == 1000 and len(rec) == len(keys['recap']) == 256
        assert all(r['content_tokens'] > 0 for r in rows)
        keys['coco_pairing'] = {(r['key'], r['donor_key'], r['target_tokens'], r['content_tokens']) for r in rows}
        for name, count in [('pope', 9000), ('sugarcrepe', 7511), ('imagenet100_zeroshot', 1000)]:
            data = lines(find(d / 'likelihood', name + '.jsonl')); finite(data)
            keys[name] = {r['key'] for r in data}
            assert len(data) == len(keys[name]) == count
            if name == 'pope':
                assert len({r['image_key'] for r in data}) == 500
                assert all('llr_text' in r and 'logp_image' in r for r in data)
            if name == 'imagenet100_zeroshot':
                assert all(r['correct_no_period'] in (0, 1, False, True) for r in data)
                keys['imagenet_labels'] = {(r['key'], r['label']) for r in data}
        judges = load_judge_passes(d / 'judge')
        assert set(judges)=={'images','counts'}
        keys['judge']=set(judges['images'].tolist())
        assert len(judges['images'])==len(keys['judge'])==300
        assert judges['counts'].shape==(1,300,3)
        import numpy as np
        assert np.isfinite(judges['counts']).all() and (judges['counts']>=0).all()
        assert (judges['counts'][:,:,0]+judges['counts'][:,:,1]<=judges['counts'][:,:,2]).all()
        if reference is None:
            reference = keys
        else:
            assert reference == keys, 'paired identities, donor keys, token counts or labels differ'
    return {k: len(v) for k, v in reference.items()}


def readout_module(repo):
    spec = importlib.util.spec_from_file_location('sma66_approved_readout', Path(repo) / 'experiments' / ID / 'readout.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def check_outputs(output, repo):
    r = readout_module(repo); output = Path(output)
    assert len(r.CONTRASTS) == 13 and len(r.INTERACTIONS) == 3 and len(r.BENCHMARKS) == 15
    filenames = [b + '-vs-' + a + '.json' for b, a in r.CONTRASTS.values()]
    filenames += ['interaction-' + name.replace(' ', '-') + '.json' for name in r.INTERACTIONS]
    assert {p.name for p in output.iterdir() if p.is_file()} == set(filenames) | {'readout.json', 'readout.md'}
    for name in filenames:
        compared = load(output / name)
        for benchmark, path, *_ in r.BENCHMARKS:
            entry = r.dig(compared, path); assert entry is not None, benchmark
            assert math.isfinite(entry['difference']) and len(entry['ci95']) == 2
            assert all(math.isfinite(v) for v in entry['ci95']) and entry['ci95'][0] <= entry['ci95'][1]
    contrasts, interactions = r.classify(output)
    found = r.outcomes(contrasts, interactions); result = load(output / 'readout.json')
    assert result == dict(contrasts=contrasts, interactions=interactions, outcomes=found)
    assert (output / 'readout.md').read_text().strip() == r.markdown(contrasts, interactions, found).strip()
    assert all(r.PERIOD_FREE in rows for rows in [*contrasts.values(), *interactions.values()])
    return dict(contrasts=13, interactions=3, benchmarks=15, outcomes=found,
                period_free_fallback_used=False, scientific_acceptance=False)


if __name__ == '__main__':
    mode, root, repo = sys.argv[1:]; sys.path.insert(0, str(Path(repo) / 'devtools'))
    print(json.dumps(check_inputs(root) if mode == 'inputs' else check_outputs(root, repo), allow_nan=False))
