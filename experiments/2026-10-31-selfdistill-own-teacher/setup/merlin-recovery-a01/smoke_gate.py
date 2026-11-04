"""Per-arm gates under the owner's 2026-11-04 release decision; read-only."""
import hashlib
import json
import math
from pathlib import Path

from metric_guard import GateFailure, relative
from eval_gate import validate as validate_evaluations

ARMS = {
    89: ['n-selfdistill-own'],
    93: ['n-reader', 'n-reader-avr', 'n-reader-sep', 'n-reader-text-kv', 'n-reader-kv-copy', 'n-reader-gains'],
    94: ['x-route-anneal', 'x-route-floor', 'x-route-straight', 'x-route-straight-keys', 'x-route-priced'],
}


def build(pr, head, controls, arm):
    assert arm in ARMS[pr]
    assert set(controls) == set(ARMS[pr] + (['x-dist'] if pr == 94 else []))
    bindings = []

    def read(path, expected_sha=None):
        data = Path(path).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if expected_sha is not None:
            assert digest == expected_sha
        bindings.append({'path': str(path), 'sha256': digest})
        return json.loads(data)

    def pending(reason, failed=False):
        return {'schema': 2, 'pr': pr, 'head': head, 'arm': arm,
                'status': 'blocked' if failed else 'pending', 'formal_allowed': False,
                'eligible_arms': [], 'reason': reason, 'bindings': bindings}

    def step1(which):
        work = Path(controls[which]) / 'worker'
        path = work / f'train-{which}-step1.json'
        if not path.exists():
            return None
        start = read(work / 'start.json')
        assert start['head'] == head
        record = read(path)
        row = record['row']
        assert row['step'] == 1 and math.isfinite(float(row['loss']))
        return record

    work = Path(controls[arm]) / 'worker'
    if not (work / 'completion.json').exists():
        return pending('own smoke is not terminal')
    completion = read(work / 'completion.json')
    assert completion['head'] == head
    if completion['status'] != 'passed' or completion['exit_code'] != 0:
        return pending('own smoke failed', failed=True)
    gate = read(work / 'smoke-gate.json')
    assert gate['head'] == head and gate['status'] == 'passed' and not gate['failures']
    assert gate['train_steps'] == 4 and gate['train_gpus'] == 4 and arm in gate['passed']
    evaluation = validate_evaluations(pr, arm, gate['passed'][arm], gate['probes'], read)
    own = step1(arm)
    assert own and own['row'] == gate['passed'][arm]['step1']
    cross = {}
    if pr == 93 and arm == 'n-reader-text-kv':
        reference = step1('n-reader-sep')
        if reference is None:
            return pending('SEP step-1 reference unavailable')
        try:
            cross['text-kv-vs-sep'] = relative(own['row'], reference['row'], 1e-4)
        except GateFailure as error:
            return pending({'text-kv-vs-sep': error.values}, failed=True)
    if pr == 94:
        anchor = step1('x-dist')
        if anchor is None:
            return pending('required X-dist step-1 comparator unavailable')
        assert anchor['anchor']['loss']['relative_error'] <= 1e-4
        records = {which: step1(which) for which in ARMS[pr]}
        missing = [which for which, record in records.items() if record is None]
        if missing:
            return pending({'missing_five_arm_step1': missing})
        losses = {which: float(record['row']['loss']) for which, record in records.items()}
        span = (max(losses.values()) - min(losses.values())) / max(abs(min(losses.values())), 1e-30)
        cross['five-arm-step1'] = {'values': losses, 'relative_span': span, 'tolerance': 1e-4}
        if span > 1e-4:
            return pending({'five-arm-step1': cross['five-arm-step1']}, failed=True)
    return {'schema': 2, 'pr': pr, 'head': head, 'arm': arm, 'status': 'passed',
            'formal_allowed': True, 'eligible_arms': [arm], 'passed_smokes': {arm: gate['passed'][arm]},
            'cross_anchors': cross, 'bindings': bindings, 'scientific_acceptance': False,
            'evaluation': evaluation,
            'release_policy': 'own smoke and required step-1 comparisons; no unrelated completion barrier'}
