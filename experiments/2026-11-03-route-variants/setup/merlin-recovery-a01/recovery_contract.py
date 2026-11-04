"""Bind the owner's post-hoc acceptance to the unchanged terminal evidence."""
import hashlib
import json
import math
from pathlib import Path

APPROVALS = {89: 6635535334, 93: 6635535910, 94: 6635536429}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accept(setup, pr, arm, head, read=None):
    setup = Path(setup)
    if read is None:
        def read(path, expected=None):
            data = Path(path).read_bytes()
            if expected is not None:
                assert hashlib.sha256(data).hexdigest() == expected
            return json.loads(data)
    approval = read(setup / 'recovery-approval.json')
    assert approval['id'] == APPROVALS[pr] and approval['pr'] == pr
    assert approval['accept_posthoc'] and approval['missing_evaluations_only'] and approval['no_smoke_rerun']
    bundle = read(setup / 'accepted-audits.json')
    record = bundle['arms'][arm]
    audit = read(setup / record['audit'], record['audit_sha256'])
    assert audit['pr'] == pr and audit['arm'] == arm and audit['head'] == head
    assert audit['posthoc_only'] and not audit['live_guard_validated']
    assert audit['checkpoint_step'] == 4 and audit['world_size'] == 4
    assert audit['child_exit_code'] == 0 and audit['wrapper_exit_code'] == 2
    assert audit['all_checkpoint_metrics_finite'] and audit['original_startup_config_checks_passed']
    assert not audit['posthoc_guard_failures'] and audit['peak_memory_allocated_gib'] < 80
    values = {}
    for item in record['bindings']:
        values[item['name']] = read(item['path'], item['sha256']) if not item['name'].endswith('.jsonl') else None
        if item['name'].endswith('.jsonl'):
            assert sha(item['path']) == item['sha256']
    state = values['training/checkpoint-4/trainer_state.json']
    complete = values['training/checkpoint-4/checkpoint_complete.json']
    original = values['worker/completion.json']
    assert original['status'] == 'failed' and original['child_exit_code'] == 0 and original['head'] == head
    assert state['global_step'] == complete['global_step'] == 4 and complete['world_size'] == 4
    rows = [row for row in state['log_history'] if 'loss' in row]
    assert [r['step'] for r in rows] == [1, 2, 3, 4] and rows[0] == audit['step1']
    assert all(math.isfinite(float(v)) for row in rows for v in row.values())
    return dict(status='accepted-posthoc', approval_id=approval['id'], head=head, arm=arm, step1=audit['step1'], checkpoint=record['checkpoint'], checkpoint_step=4, world_size=4, live_guard_validated=False, original_worker_status='failed', original_receipts_unchanged=True, audit_sha256=record['audit_sha256'])
