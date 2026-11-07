"""Release one formal arm from accepted training evidence and missing-only eval."""
import hashlib
import json
from pathlib import Path
from eval_gate import validate as validate_evaluations
from metric_guard import relative
from recovery_contract import accept

ARMS = {89: ['n-selfdistill-own'], 93: ['n-reader','n-reader-avr','n-reader-sep','n-reader-text-kv','n-reader-kv-copy','n-reader-gains'], 94: ['x-route-anneal','x-route-floor','x-route-straight','x-route-straight-keys','x-route-priced']}


def build(setup, pr, head, controls, arm):
    setup = Path(setup); bindings = []
    assert arm in ARMS[pr]
    def read(path, expected=None):
        path = Path(path); data = path.read_bytes(); h = hashlib.sha256(data).hexdigest()
        if expected is not None:
            assert h == expected
        bindings.append(dict(path=str(path),sha256=h))
        return json.loads(data)
    def pending(reason, failed=False):
        return dict(schema=3,pr=pr,head=head,arm=arm,status='blocked' if failed else 'pending',formal_allowed=False,eligible_arms=[],reason=reason,bindings=bindings)
    training = accept(setup, pr, arm, head, read)
    own = Path(controls[arm])/'worker'
    if not (own/'completion.json').exists():
        return pending('own missing-only evaluation not terminal')
    completion = read(own/'completion.json')
    assert completion['head'] == head
    if completion['status'] != 'passed' or completion['exit_code'] != 0:
        return pending('own remaining evaluation failed', True)
    result = read(own/'evaluation-complete.json')
    assert result['head'] == head and result['status'] == 'passed' and result['arm'] == arm
    assert result['training_evidence']['audit_sha256'] == training['audit_sha256']
    assert result['training_steps_executed'] == 0
    cache = read(own/'checkpoint-cache.json')
    assert cache['status'] == 'passed' and cache['full_sha256_verified']
    assert cache['source'] == training['checkpoint'] and result['passed']['checkpoint'] == cache['local_root']
    evaluation = validate_evaluations(pr,arm,result['passed'],result['probes'],read)
    cross = {}
    if pr == 93 and arm == 'n-reader-text-kv':
        reference = accept(setup,pr,'n-reader-sep',head,read)
        cross['text-kv-vs-sep'] = relative(training['step1'],reference['step1'],1e-4)
    if pr == 94:
        comparator = accept(setup,pr,'x-dist',head,read)
        anchors = read(setup/'anchors.json')
        cross['x-dist'] = relative(comparator['step1'],anchors['x-dist']['step1'],1e-4)
        rows = {a: accept(setup,pr,a,head,read)['step1'] for a in ARMS[pr]}
        losses = {a:r['loss'] for a,r in rows.items()}
        span = (max(losses.values())-min(losses.values()))/max(abs(min(losses.values())),1e-30)
        assert span <= 1e-4
        cross['five-arm-step1'] = dict(values=losses,relative_span=span,tolerance=1e-4)
        reference_work = Path(controls['x-dist'])/'worker'
        if not (reference_work/'completion.json').exists():
            return pending('required X-dist pass-through probe not terminal')
        reference_completion = read(reference_work/'completion.json')
        if reference_completion['status'] != 'passed':
            return pending('required X-dist pass-through probe failed',True)
        probe_result = read(reference_work/'evaluation-complete.json')
        assert probe_result['head'] == head and len(probe_result['probes']) == 1
        p = probe_result['probes'][0]; probe = read(p['output'],p['sha256'])
        assert probe['pass_through_router'] is True and len(probe['static_curve']) == 28
        assert probe['layers'] == 28 and len(probe['skip']) == 28 and len(probe['per_image']) == 5
        assert probe['sdpa_backend'] == 'math' and all(abs(k-1)<1e-6 for k in probe['keep_fraction_per_layer'])
        probe_anchor = read(reference_work/'probe-anchor.json')
        assert probe_anchor['status'] == 'passed' and probe_anchor['images'] == 5 and probe_anchor['absolute_weighted_difference'] <= 1e-3
        cross['x-dist-probe'] = probe_anchor
    # Include the newline-delimited startup receipts validated by accept.
    audits = json.loads((setup/'accepted-audits.json').read_text())
    for a in ({arm,'n-reader-sep'} if pr==93 and arm=='n-reader-text-kv' else set(ARMS[94]+['x-dist']) if pr==94 else {arm}):
        for item in audits['arms'][a]['bindings']:
            if item['name'].endswith('.jsonl'):
                bindings.append(dict(path=item['path'],sha256=item['sha256']))
    bindings = list({r['path']:r for r in bindings}.values())
    return dict(schema=3,pr=pr,head=head,arm=arm,status='passed',formal_allowed=True,eligible_arms=[arm],passed_smokes={arm:dict(result['passed'],step1=training['step1'])},accepted_training=training,evaluation=evaluation,cross_anchors=cross,bindings=bindings,scientific_acceptance=False,release_policy='own remaining evaluation plus required shared anchors; no unrelated arm barrier')
