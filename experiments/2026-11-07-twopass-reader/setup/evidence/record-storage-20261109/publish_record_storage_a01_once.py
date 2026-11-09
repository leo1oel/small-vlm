"""Publish the verified Git-only lossless storage change exactly once."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

from record_storage import verify

D = Path(__file__).parent
W = D / 'pr-101'
H = D / 'record-storage-a01'
EXP = 'experiments/2026-11-07-twopass-reader'
E = W / EXP
c = json.loads((H / 'preparation.json').read_text())


def run(*args):
    return subprocess.check_output(args, cwd=W, stderr=subprocess.PIPE)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


assert c['status'] == 'prepared-validated-not-published'
assert run('git', 'rev-parse', 'HEAD').decode().strip() == c['previous']
assert run('git', 'branch', '--show-current').decode().strip() == c['branch']
assert run('git', 'ls-remote', 'origin', 'refs/heads/' + c['branch']).decode().split()[0] == c['previous']
assert not run('git', 'diff', '--cached', '--name-only').strip()
assert 'commit: ' + c['scientific_commit'] in (E / 'README.md').read_text()
prior = json.loads((H / 'feedback.json').read_text())
for key, endpoint in {'pr': 'pulls/101', 'comments': 'issues/101/comments?per_page=100',
                      'reviews': 'pulls/101/reviews?per_page=100',
                      'reviewcomments': 'pulls/101/comments?per_page=100'}.items():
    value = json.loads(run('gh', 'api', 'repos/leo1oel/small-vlm/' + endpoint))
    if key == 'pr':
        assert value['head']['sha'] == c['scientific_commit'] and value['merged']
    else:
        assert value == prior[key], 'Review changed feedback before publication'
assert json.loads((H / 'local-validation.json').read_text())['prek_exit_code'] == 0
for relative, identity in c['files'].items():
    raw = verify(E / relative, identity)
    assert raw == (H / 'raw-backups' / relative).read_bytes()
    assert raw == run('git', 'show', c['previous'] + ':' + EXP + '/' + relative)
run('/tmp/small-vlm-sma66-20261109/a01/prep-venv/bin/python', 'devtools/experiments.py', 'check')
run('git', 'diff', '--check')
status = run('git', 'status', '--porcelain', '--untracked-files=all').decode().splitlines()
paths = [line[3:] for line in status]
assert paths and all(path.startswith(EXP + '/') for path in paths)
deleted = {line[3:] for line in status if line[:2].strip() == 'D'}
assert deleted == {EXP + '/' + name for name in c['files']}
present = {path: sha((W / path).read_bytes()) for path in paths if path not in deleted}
with (H / 'publish.invoked').open('x') as out:
    out.write(datetime.datetime.now(datetime.timezone.utc).isoformat() + '\n')
run('git', 'add', '--', *paths)
assert set(run('git', 'diff', '--cached', '--name-only').decode().splitlines()) == set(paths)
for path, digest in present.items():
    assert sha(run('git', 'show', ':' + path)) == digest
assert set(run('git', 'diff', '--cached', '--name-only', '--diff-filter=D').decode().splitlines()) == deleted
run('git', '-c', 'core.commitGraph=false', '-c', 'user.name=Shuai Liu',
    '-c', 'user.email=76559926+choiszt@users.noreply.github.com',
    'commit', '-m', 'docs: archive SMA-65 input manifests losslessly')
head = run('git', 'rev-parse', 'HEAD').decode().strip()
for path, digest in present.items():
    assert sha(run('git', 'show', head + ':' + path)) == digest
tree = set(run('git', 'ls-tree', '-r', '--name-only', head, '--', EXP).decode().splitlines())
assert not deleted & tree
commit = dict(head=head, previous=c['previous'], present=present, archived_original_paths=sorted(deleted),
              original_sha256_verified=True, scientific_commit=c['scientific_commit'])
(H / 'commit.json').open('x').write(json.dumps(commit, indent=2) + '\n')
run('git', 'push', '--no-thin', 'origin', 'HEAD:refs/heads/' + c['branch'])
assert run('git', 'ls-remote', 'origin', 'refs/heads/' + c['branch']).decode().split()[0] == head
ref = json.loads(run('gh', 'api', 'repos/leo1oel/small-vlm/git/ref/heads/' + c['branch']))
assert ref['object']['sha'] == head and not run('git', 'status', '--porcelain').strip()
receipt = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), status='committed-pushed-verified',
               head=head, before_bytes=c['before_bytes'], after_bytes=sum(p.stat().st_size for p in E.rglob('*') if p.is_file()),
               cap_bytes=c['cap_bytes'], source_files=6, original_sha256_verified=True, ls_remote_verified=True,
               api_verified=True, scheduler_calls=0, new_comments=0, deployed_package_mutations=0)
(H / 'push.json').open('x').write(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt))
