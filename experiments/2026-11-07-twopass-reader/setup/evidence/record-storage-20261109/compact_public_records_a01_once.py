"""Losslessly archive six large Git-only public manifests; no remote mutation."""
import datetime
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from record_storage import verify

D = Path(__file__).parent
W = D / 'pr-101'
EXP = 'experiments/2026-11-07-twopass-reader'
E = W / EXP
H = D / 'record-storage-a01'
SCIENCE = '16c9545e2cf2d8aaddb06c108df1efe47bf97608'
F = Path('/tmp/small-vlm-hf-delivery-20261108/feedback-continuation-20261109T102222Z.json')


def run(*args):
    return subprocess.check_output(args, cwd=W, stderr=subprocess.PIPE)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


assert not H.exists() and not run('git', 'status', '--porcelain').strip()
old = run('git', 'rev-parse', 'HEAD').decode().strip()
assert old == '00e9a6e5d84aa57501b6031299d57151eb5b303a'
branch = run('git', 'branch', '--show-current').decode().strip()
assert branch == 'exp/sma-65-2026-11-07-twopass-reader'
assert run('git', 'ls-remote', 'origin', 'refs/heads/' + branch).decode().split()[0] == old
reviewed = json.loads(F.read_text())['prs']['101']
feedback = {}
for key, endpoint in {'pr': 'pulls/101', 'comments': 'issues/101/comments?per_page=100',
                      'reviews': 'pulls/101/reviews?per_page=100',
                      'reviewcomments': 'pulls/101/comments?per_page=100'}.items():
    feedback[key] = json.loads(run('gh', 'api', 'repos/leo1oel/small-vlm/' + endpoint))
assert feedback['pr']['head']['sha'] == SCIENCE and feedback['pr']['merged']
for key in ('comments', 'reviews', 'reviewcomments'):
    assert len(feedback[key]) < 100 and feedback[key] == reviewed[key]

folders = ('merlin-a03-smoke-eval', 'merlin-a04-smoke-eval', 'merlin-posteval-package-a02')
files = []
for folder in folders:
    for name in ('scores-inputs.json', 'models-eval-inputs.json'):
        source = E / 'setup' / folder / name
        raw = source.read_bytes()
        assert not source.is_symlink() and raw == run('git', 'show', old + ':' + str(source.relative_to(W)))
        assert not source.with_suffix('.json.gz').exists()
        assert len(raw) in (3036367, 561927)
        stored = gzip.compress(raw, mtime=0)
        assert gzip.decompress(stored) == raw and len(stored) < len(raw)
        files.append((source, raw, stored))
H.mkdir()
(H / 'feedback.json').write_text(json.dumps(feedback, indent=2) + '\n')
before_bytes = sum(p.stat().st_size for p in E.rglob('*') if p.is_file())
identities = {}
for source, raw, stored in files:
    relative = str(source.relative_to(E))
    backup = H / 'raw-backups' / relative
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.open('xb').write(raw)
    assert backup.read_bytes() == raw
    identities[relative] = dict(bytes=len(raw), sha256=sha(raw), source_commit=old,
                                source_blob_path=str(source.relative_to(W)),
                                stored_name=source.name + '.gz', stored_path=relative + '.gz',
                                stored_bytes=len(stored), stored_sha256=sha(stored), compression='gzip')
(H / 'planned.json').open('x').write(json.dumps(identities, indent=2) + '\n')
(H / 'compact.invoked').open('x').write(datetime.datetime.now(datetime.timezone.utc).isoformat() + '\n')
for source, raw, stored in files:
    target = source.with_suffix('.json.gz')
    temporary = target.with_name(target.name + '.tmp-a01')
    temporary.open('xb').write(stored)
    assert gzip.decompress(temporary.read_bytes()) == raw
    temporary.rename(target)
assert all(gzip.decompress(source.with_suffix('.json.gz').read_bytes()) == raw for source, raw, _ in files)
for source, raw, _ in files:
    assert source.read_bytes() == raw
    source.unlink()
for relative, identity in identities.items():
    verify(E / relative, identity)

destination = E / 'setup/evidence/record-storage-20261109'
destination.mkdir(parents=True, exist_ok=False)
for name in ('record_storage.py', 'test_record_storage.py', 'record-storage-validation-a01.json',
             'prepare_closeout_records_once.py', 'publish_closeout_records_once.py',
             'compact_public_records_a01_once.py'):
    (destination / name).open('xb').write((D / name).read_bytes())
(destination / 'compression.json').open('x').write(json.dumps(identities, indent=2) + '\n')
note = ('# Public record storage\n\n'
        'Six large input-manifest copies in the Git record are stored as lossless `.json.gz` files. '
        'The deployed manifests, configs, jobs and all scientific inputs are unchanged. '
        'The original Git blobs and local backups remain retained.\n\n'
        '`compression.json` binds each original path, original byte count and SHA256 to its stored gzip '
        'path, byte count and SHA256. Decompress the selected file into a separate inspection directory '
        'before using its original name; its decompressed bytes must match the recorded original SHA256. '
        'Existing source hashes refer to those unchanged decompressed bytes.\n\n'
        'The local reporting helper accepts either the original raw record or its verified gzip representation '
        'and rejects an ambiguous pair, corrupt gzip or a mismatching original SHA256. Eight CPU fixtures passed. '
        'No runner, runtime, dataset, checkpoint, metric, upload or submission is changed by this storage operation.\n')
(destination / 'README.md').write_text(note)
for folder in folders:
    (E / 'setup' / folder / 'STORED-MANIFESTS.md').open('x').write(
        '# Stored public manifests\n\n'
        'The Git copies of `scores-inputs.json` and `models-eval-inputs.json` are lossless gzip archives. '
        'Their original byte and SHA256 identities are unchanged. '
        'See [storage identities and inspection instructions](../evidence/record-storage-20261109/README.md). '
        'The canonical deployed package remains unchanged.\n')
spec = E / 'README.md'
spec.write_text(spec.read_text() + '\n- 2026-11-09: losslessly gzip-archived six duplicated large public input '
                'manifests in the Git documentation copy, preserving their original Git blobs, local backups '
                'and complete byte/SHA256 identities. [Storage validation and reconstruction map]'
                '(setup/evidence/record-storage-20261109/README.md). This creates room under the existing '
                '25 MiB experiment-record cap for the remaining prescribed result files. Eight CPU fixtures '
                'and complete decompression/hash checks passed; no deployed package or scientific input changed.\n')
run('/tmp/small-vlm-sma66-20261109/a01/prep-venv/bin/python', 'devtools/experiments.py', 'check')
after_bytes = sum(p.stat().st_size for p in E.rglob('*') if p.is_file())
record = dict(status='prepared-validated-not-published', at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              previous=old, branch=branch, scientific_commit=SCIENCE, files=identities,
              before_bytes=before_bytes, after_bytes=after_bytes, cap_bytes=25 << 20,
              original_backups=str(H / 'raw-backups'), remote_mutations=0, scheduler_calls=0,
              original_sha256_verified=True)
(H / 'preparation.json').open('x').write(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))
