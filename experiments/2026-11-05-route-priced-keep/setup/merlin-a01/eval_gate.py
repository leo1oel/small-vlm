"""Verify immutable public smoke outputs before a per-arm formal release."""
import math
from pathlib import Path


def validate(pr, arm, passed, probes, read):
    cp = passed['checkpoint']
    scores = passed['scores']
    expected_modes = ['two_pass', 'single'] if pr == 89 else ['single']
    observed = []
    nlls = []
    captions = 0
    for score in scores:
        path = Path(score['output'])
        data = read(path, score['sha256'])
        if 'caption_count' in score:
            assert pr == 93 and score['caption_count'] == 20 and score['max_new_tokens'] == 64
            assert isinstance(data, dict) and len(data) == 20
            assert all(isinstance(value, str) and value.strip() for value in data.values())
            meta = read(path.with_name('capeval-captions.metadata.json'))
            assert meta['checkpoint'] == cp and meta['num_images'] == 20
            assert meta['decoding']['max_new_tokens'] == 64
            captions += 1
            continue
        mode = data['self_distill_path']
        assert data['checkpoint'] == cp and data['sdpa_backend'] == 'math'
        if 'path' in score:
            assert score['path'] == mode
        observed.append(mode)
        rows = data['rows']
        assert len(rows) == len({row['key'] for row in rows}) == 20
        conditions = ['correct', 'shuffled', 'blank']
        assert data['aggregate']['conditions'] == conditions
        values = data['aggregate']['caption_token_weighted_nll']
        assert len(values) == 3 and all(math.isfinite(v) for v in values)
        tokens = sum(row['target_tokens'] - 1 for row in rows)
        assert tokens > 0 and all(row['target_tokens'] > 1 for row in rows)
        for index, condition in enumerate(conditions):
            totals = []
            for row in rows:
                total, eos = row[condition + '_nll_sum'], row[condition + '_eos_nll']
                assert math.isfinite(total) and math.isfinite(eos)
                totals.append(total - eos)
            assert abs(sum(totals) / tokens - values[index]) <= 1e-10
        assert abs(score['nll'] - values[0]) <= 1e-10
        nlls.append(values[0])
        if pr in (94, 95):
            keep = data['image_depth_router']['keep_fraction_per_layer']
            assert len(keep) == 28 and all(abs(k - 1) < 1e-6 for k in keep)
    assert observed == expected_modes and captions == (1 if pr == 93 else 0)
    assert len(scores) == len(expected_modes) + captions
    if pr == 89:
        assert nlls[0] != nlls[1]
    assert len(probes) == (1 if pr == 94 and arm == 'x-route-priced' else 0)
    for probe in probes:
        data = read(Path(probe['output']), probe['sha256'])
        assert data['checkpoint'] == cp and data['sdpa_backend'] == 'math'
        assert data['layers'] == 28 and len(data['skip']) == 28 and len(data['per_image']) == 5
        keep = data['keep_fraction_per_layer']
        assert len(keep) == 28 and all(abs(k - 1) < 1e-6 for k in keep)
    return {'status': 'passed', 'score_modes': observed, 'caption_files': captions,
            'conditions': ['correct', 'shuffled', 'blank'], 'samples_per_score': 20,
            'nll': nlls, 'probe_files': len(probes)}
