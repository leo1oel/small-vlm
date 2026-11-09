"""Audit every recovery archive against the frozen source inventory and restoration proof."""
import collections
import datetime
import hashlib
import json
from pathlib import Path
import re
import stat
import sys

H = Path(__file__).parent


def audit(plan, config, completion, manifest):
    assert completion['status'] == manifest['status'] == 'passed'
    assert completion['source_files'] == len(plan['files']) == len(manifest['files']) == 715
    assert completion['source_bytes'] == manifest['source_bytes'] == plan['source_bytes'] == 417236919014
    assert completion['full_restoration_verified'] is True and completion['persistent_full_sha_verified'] is True
    assert completion['originals_preserved'] is manifest['originals_preserved'] is True
    assert completion['hf_uploaded'] is manifest['hf_uploaded'] is False
    assert manifest['training_changed'] is False
    assert manifest['source_inventory_sha256'] == plan['source_inventory_sha256']
    assert completion['manifest'] == str(Path(config['output']) / 'MANIFEST.json')
    expected = {row['relative']: row for row in plan['files']}
    actual = {row['relative']: row for row in manifest['files']}
    assert len(expected) == len(actual) == 715 and set(actual) == set(expected)
    checkpoints = collections.defaultdict(list)
    for relative, row in actual.items():
        source = expected[relative]
        path = Path(relative)
        assert not path.is_absolute() and '..' not in path.parts
        assert row['source'] == source['source'] and row['source_bytes'] == source['bytes']
        assert row['source_worker_stat'][1:] == source['source_stat'][1:]
        assert row['source_worker_stat'][2] == row['source_bytes']
        assert stat.S_ISREG(row['source_worker_stat'][5])
        assert row['archive'] == str(Path(config['output']) / (relative + '.gz'))
        assert row['archive_bytes'] > 0 and row['archive_worker_stat'][2] == row['archive_bytes']
        assert stat.S_ISREG(row['archive_worker_stat'][5])
        assert row['compression'] == 'gzip-6' and row['persistent_full_sha_verified'] is True
        assert all(re.fullmatch('[0-9a-f]{64}', row[key]) for key in ('source_sha256', 'archive_sha256'))
        assert row['restore'] == dict(restored_bytes=row['source_bytes'], restored_sha256=row['source_sha256'])
        checkpoints[str(path.parent)].append(path.name)
    expected_names = {'optimizer.pt', 'scheduler.pt', 'training_args.bin'}
    expected_names.update('rng_state_' + str(rank) + '.pth' for rank in range(4))
    expected_names.update('energon_state_rank' + str(rank) + '.pt' for rank in range(4))
    assert len(checkpoints) == 65 and all(set(names) == expected_names and len(names) == 11 for names in checkpoints.values())
    raw = sum(row['source_bytes'] for row in manifest['files'])
    compressed = sum(row['archive_bytes'] for row in manifest['files'])
    assert raw == 417236919014 and compressed == completion['archive_bytes'] == manifest['archive_bytes']
    return dict(status='passed', source_files=715, checkpoints=65, source_bytes=raw,
                archive_bytes=compressed, full_restoration_verified=True,
                persistent_full_sha_verified=True, originals_preserved=True,
                hf_uploaded=False, training_changed=False)


if __name__ == '__main__':
    completion_path, manifest_path = map(Path, sys.argv[1:])
    completion = json.loads(completion_path.read_text())
    raw = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(raw).hexdigest()
    assert manifest_sha == completion['manifest_sha256']
    config_path = H / 'package-resume-a02/configs/package-resume-a02.json'
    config = json.loads(config_path.read_text())
    plan_path = H / 'package-resume-a02/PLAN.json'
    assert hashlib.sha256(plan_path.read_bytes()).hexdigest() == config['sources']['PLAN.json']
    result = audit(json.loads(plan_path.read_text()), config, completion, json.loads(raw))
    result.update(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  completion=str(completion_path), completion_sha256=hashlib.sha256(completion_path.read_bytes()).hexdigest(),
                  manifest=str(manifest_path), manifest_sha256=manifest_sha,
                  config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())
    with (H / 'resume-packaging-audit.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))
