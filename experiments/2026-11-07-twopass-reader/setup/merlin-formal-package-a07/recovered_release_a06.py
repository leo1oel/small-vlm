"""Assemble an explicit owner release from immutable, complete recovered smokes."""
import hashlib
import json
import math

HEAD = '16c9545e2cf2d8aaddb06c108df1efe47bf97608'
ARMS = ['n-twopass', 'n-twopass-sep']


def build(audits, owner, package, now):
    assert owner['head'] == HEAD and owner['formal_release'] is True
    assert owner['arms'] == ARMS and owner['seed'] == 42
    assert owner['source'] == 'explicit-owner-relay-in-current-conversation'
    assert set(audits) == set(ARMS)
    bindings = {}
    for arm, audit in audits.items():
        assert audit['head'] == HEAD and audit['arm'] == arm
        assert audit['status'] == 'passed' and audit['all_prescribed_arm_checks_passed'] is True
        assert audit['training_steps'] == 4 and audit['training_gpus'] == 4
        assert 0 < audit['peak_memory_gib'] < 80 and audit['training_replayed'] is False
        assert set(audit['step1']) == {'loss', 'caption_two_pass_ce'}
        for key, value in audit['anchor'].items():
            assert key in audit['step1'] and value['tolerance'] == 1e-4
            assert math.isfinite(value['actual']) and math.isfinite(value['reference'])
            error = abs(value['actual']-value['reference']) / abs(value['reference'])
            assert error <= 1e-4 and value['actual'] == audit['step1'][key]
        assert set(audit['anchor']) == set(audit['step1'])
        ev, judge = audit['evaluation'], audit['judge']
        assert ev['status'] == judge['status'] == 'passed'
        assert ev['samples'] == ev['caption_count'] == judge['samples'] == 20
        assert ev['self_distill_path'] == 'two_pass' and judge['passes'] == 1
        assert judge['summary']['n_images'] == 20 and judge['summary']['total1'] == 983
        assert len(audit['bindings']) >= 40
        for row in audit['bindings']:
            assert '.private.' not in row['path']
            old = bindings.setdefault(row['path'], row['sha256'])
            assert old == row['sha256']
    p, pr = [audits[a]['step1'] for a in ARMS]
    for k in p:
        assert abs(pr[k]-p[k])/abs(p[k]) <= 1e-4
    for name, value in [('owner-release.json', owner), *[(a+'-complete-audit.json', audits[a]) for a in ARMS]]:
        raw = (json.dumps(value, indent=2, sort_keys=True)+'\n').encode()
        bindings[package+'/'+name] = hashlib.sha256(raw).hexdigest()
    return dict(status='passed', at=now, head=HEAD, formal_allowed=True, eligible_arms=ARMS,
                p_step1=p, smokes=audits, owner_release=owner,
                interpretation='Recovered full smoke audits plus explicit owner release; historical failed wrappers and original audit holds remain intact.',
                bindings=[dict(path=p, sha256=h) for p, h in sorted(bindings.items())],
                training_replayed=False, scientific_acceptance=False)
