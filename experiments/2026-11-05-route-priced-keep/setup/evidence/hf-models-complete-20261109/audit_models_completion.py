"""Audit the fixed-revision full-readback receipts against every frozen model payload."""
from pathlib import Path
import collections
import datetime
import hashlib
import json
import re
import sys

H = Path(__file__).parent
plan_raw = (H / 'package-a02/PLAN.json').read_bytes()
plan_sha256 = hashlib.sha256(plan_raw).hexdigest()
assert plan_sha256 == '32ce7520e6ec2646485f7b79bb14e3a717f6114c2570fe34e8eb6103402a9f5c'
plan = json.loads(plan_raw)
completion = Path(sys.argv[1])
done = json.loads(completion.read_text())
assert done['status'] == 'passed' and done['full_byte_sha_readback'] is True and done['private'] is True
assert done['uploaded_bytes'] == 231014461779
config_raw = (H / 'package-a06/configs/upload-models-a06.json').read_bytes()
assert hashlib.sha256(config_raw).hexdigest() == '926a3ba40d6f46411122668b85de36057b1f4488772ab2e2a25517d0b77fdbe9'
config = json.loads(config_raw)
assert config['sources']['FULL_PLAN.json'] == plan_sha256
assert hashlib.sha256((H / 'package-a06/FULL_PLAN.json').read_bytes()).hexdigest() == plan_sha256
assert done['previous_accepted_models_sha256'] == config['sources']['previous-accepted-models.json']
assert done['previous_dataset_delivery_manifest_sha256'] == config['sources']['previous-dataset-delivery.json']
start = json.loads((completion.parent / 'start.json').read_text())
assert start['config_sha256'] == hashlib.sha256((H / 'package-a06/configs/upload-models-a06.json').read_bytes()).hexdigest()
expected = {batch['id']: batch for batch in plan['batches']}
actual = {batch['batch']: batch for batch in done['results']}
assert len(actual) == len(done['results']) == 65 and set(actual) == set(expected)
experiments = collections.defaultdict(lambda: dict(checkpoints=0, model_files=0, model_bytes=0, payload_files=0, payload_bytes=0, revisions=[]))
for name, batch in actual.items():
    assert batch['repo'] == 'funnyhappy2/small-vlm-checkpoints' and batch['kind'] == 'model'
    assert batch['private'] is True and re.fullmatch('[0-9a-f]{40}', batch['revision'])
    want = {'delivery-20261108-a01/' + file['relative']: file for file in expected[name]['files']}
    got = {file['path']: file for file in batch['files']}
    assert len(got) == len(batch['files']) and set(got) == set(want)
    group = next(iter(want)).split('/')[1]
    row = experiments[group]
    row['checkpoints'] += 1
    row['revisions'].append(dict(checkpoint=name, revision=batch['revision']))
    for path, file in got.items():
        assert file['bytes'] == want[path]['bytes'] and file['sha256'] == want[path]['sha256']
        assert file['revision'] == batch['revision'] and file['full_remote_readback'] is True
        row['payload_files'] += 1
        row['payload_bytes'] += file['bytes']
        if want[path].get('source_stat') is not None:
            row['model_files'] += 1
            row['model_bytes'] += file['bytes']
assert {name: row['checkpoints'] for name, row in experiments.items()} == {'SMA-59': 5, 'SMA-60': 30, 'SMA-61': 10, 'SMA-62': 20}
assert sum(row['model_files'] for row in experiments.values()) == 620
assert sum(row['payload_files'] for row in experiments.values()) == 685
assert sum(row['model_bytes'] for row in experiments.values()) == 231014301023
assert sum(row['payload_bytes'] for row in experiments.values()) == done['uploaded_bytes']
result = dict(status='passed', at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              scope='65 accepted model checkpoints, not the additional resume state',
              model_checkpoints=65, model_files=620, model_bytes=231014301023, payload_files=685,
              frozen_full_plan_sha256=plan_sha256,
              payload_bytes=done['uploaded_bytes'], private=True, full_fixed_revision_byte_sha_readback=True,
              completion=str(completion), remote_completion=config['control'] + '/completion.json', completion_sha256=hashlib.sha256(completion.read_bytes()).hexdigest(),
              config_sha256=hashlib.sha256((H / 'package-a06/configs/upload-models-a06.json').read_bytes()).hexdigest(),
              prior_config_sha256=hashlib.sha256((H / 'package-a02/configs/upload-models-a02.json').read_bytes()).hexdigest(),
              experiments=dict(experiments), remaining_resume_files=715, remaining_raw_resume_bytes=417236919014)
with (H / 'models-completion-audit.json').open('x') as stream:
    json.dump(result, stream, indent=2)
    stream.write('\n')
print(json.dumps({key: value for key, value in result.items() if key != 'experiments'}))
