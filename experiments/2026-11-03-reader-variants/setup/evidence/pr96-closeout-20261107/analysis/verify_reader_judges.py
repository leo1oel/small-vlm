"""Validate only collected terminal judge outputs, including exact caption binding."""
import datetime
import hashlib
import json
from pathlib import Path

N = Path(__file__).parent
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
rows = lambda p: [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
pkg = read(N / 'judge-package-pr93.json')
result = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), status='passed', arms={})
assert len(pkg['configs']) == 4
for relative in pkg['configs']:
    config = Path(pkg['local']) / relative
    c = read(config)
    tag = config.stem
    sub = read(N / ('93-' + tag + '-submission.json'))
    folder = N / 'collected/93' / tag
    transfer = read(folder / 'transfer.json')
    w = folder / 'worker'
    done, start, gate = [read(w / name) for name in ['completion.json', 'start.json', 'judge-gate.json']]
    assert transfer['accepted'] and done['status'] == gate['status'] == 'passed'
    assert done['head'] == gate['head'] == c['head'] == 'bd1aefa3609435708d065dc467f148833095b523'
    assert start['job_id'] == sub['job_id'] and start['config_sha256'] == sub['config_sha256'] == sha(config)
    assert c['gpus'] == 0 and c['seed'] == 42 and c['judge_passes'] == 3 and c['judge_workers'] == 8
    assert len(gate['passes']) == 3 and gate['benchmark_manifest_sha256'] == c['benchmark_manifest_sha256']
    bindings = read(w / 'caption-bindings.json')
    assert bindings == sub['caption_bindings']
    captions_file = N / 'assembled/93' / (c['arm'] + '-s42') / 'capeval-captions.json'
    assert sha(captions_file) == bindings[c['captions']]
    captions = read(captions_file)
    assert len(captions) == 300 and all(isinstance(v, str) and v.strip() for v in captions.values())
    passes = []
    for number, passed in enumerate(gate['passes'], 1):
        p = folder / 'outputs' / ('pass-' + str(number))
        assert passed['status'] == 'passed' and passed['images'] == 300 and passed['items'] == 14965
        for f in passed['files']:
            remote = Path(f['path'])
            assert remote.parent == Path(c['output']) / ('pass-' + str(number))
            q = p / remote.name
            assert q.stat().st_size == f['bytes'] and sha(q) == f['sha256']
        meta, errors = [read(p / name) for name in ['judge_metadata.json', 'judge_errors.json']]
        assert errors['failed'] == 0 and errors['model_name'] == c['experiment'] + '-' + c['arm'] + '-s42'
        assert meta['num_images'] == 300 and meta['num_checklist_items'] == 14965
        assert meta['captions'] == c['captions'] and meta['response_models'] == ['gpt-5.4-2026-03-05']
        prepared, evaluated, verdicts = [rows(p / name) for name in ['prepared.jsonl', 'evaluate.jsonl', 'verdicts.jsonl']]
        for records in [prepared, evaluated, verdicts]:
            assert len(records) == 300 and len({r['image_id'] for r in records}) == 300
            assert {r['image_id'] for r in records} == set(captions)
        for r in prepared + evaluated:
            assert r['caption'] == captions[r['image_id']]
        for r in evaluated:
            assert r['status'] == 'ok' and r['model_id'] == errors['model_name']
        for r in verdicts:
            assert r['status'] == 'ok' and set(r['verdicts']) <= set('ynm')
            assert r['total1'] == len(r['verdicts']) == r['yes1'] + r['no1'] + r['not_mentioned1']
            assert r['yes1'] == r['verdicts'].count('y') and r['no1'] == r['verdicts'].count('n')
        assert sum(r['total1'] for r in verdicts) == 14965
        totals = {k: sum(r[k] for r in verdicts) for k in ['yes1', 'no1', 'not_mentioned1', 'total1']}
        metrics = read(p / 'metrics.json')['models'][errors['model_name']]['summary']
        summary = read(p / 'results_summary.json')
        assert all(metrics[k] == value for k, value in totals.items())
        assert all(summary[k] == totals[v] for k, v in [('yes', 'yes1'), ('no', 'no1'), ('not_mentioned', 'not_mentioned1'), ('total', 'total1')])
        assert metrics['n_images'] == summary['n_images'] == 300 and summary['n_error'] == 0
        C = 100 * (totals['yes1'] + totals['no1']) / totals['total1']
        P = 100 * totals['yes1'] / (totals['yes1'] + totals['no1'])
        assert all(abs(value[field] - target) < .000051 for value in [metrics, summary] for field, target in [('C', C), ('P', P)])
        passes.append(dict(number=number, images=300, items=14965, failures=0,
                           verdicts_sha256=sha(p / 'verdicts.jsonl'), metadata_sha256=sha(p / 'judge_metadata.json'),
                           captions_identical_to_approved_input=True, official_metrics_reconstructed=True, C=C, P=P))
    result['arms'][c['arm']] = dict(job_id=sub['job_id'], completed_at=done['at'],
                                    completion_sha256=sha(w / 'completion.json'), gate_sha256=sha(w / 'judge-gate.json'),
                                    transfer_sha256=sha(folder / 'transfer.json'), captions_sha256=sha(captions_file),
                                    passes=passes)
(N / 'judge-closeout-validation.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(status='passed', arms=4, passes=12, image_judgments=3600, failures=0)))
