"""Return a bounded public experiment snapshot with full Azure and per-member readback."""
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tarfile
import traceback
from urllib.parse import urlsplit, urlunsplit

MAX_ARCHIVE = 64 * 1024 * 1024
HEAD = '419d042f66a2e0538ebfd07ad592edc47855dee6'
ID = '2026-11-05-route-priced-keep'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_archive(data, manifest):
    assert len(data) <= MAX_ARCHIVE
    expected = {x['path']: x for x in manifest['files']}
    assert len(expected) == len(manifest['files']) and expected
    assert all(p.startswith('experiments/' + ID + '/') and '..' not in Path(p).parts for p in expected)
    seen = set()
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        for member in archive:
            assert member.isfile() and not member.issym() and not member.islnk()
            assert member.name in expected and member.name not in seen
            assert not member.name.endswith('.private.log')
            seen.add(member.name)
            entry = expected[member.name]
            assert member.size == entry['bytes']
            body = archive.extractfile(member).read()
            assert len(body) == entry['bytes'] and sha(body) == entry['sha256']
    assert seen == set(expected)
    return {'files': len(seen), 'bytes': sum(x['bytes'] for x in expected.values()), 'per_member_sha256_verified': True}


def public_url(blob):
    url = urlsplit(blob.url)
    assert url.scheme == 'https' and not url.username and not url.password
    return urlunsplit((url.scheme, url.netloc, url.path, '', ''))


def return_snapshot(container, root, cfg, upload_file, read_back_sha256):
    root = Path(root)
    manifest_data = (root / 'MANIFEST.json').read_bytes()
    archive_data = (root / 'experiment-records.tar.gz').read_bytes()
    assert sha(manifest_data) == cfg['manifest_sha256'] and sha(archive_data) == cfg['archive_sha256']
    manifest = json.loads(manifest_data)
    assert manifest['scientific_commit'] == HEAD and manifest['experiment'] == ID
    local = verify_archive(archive_data, manifest)
    prefix = cfg['azure_prefix']
    assert prefix == 'yiming/small-vlm/runs/seed/' + ID + '/artifact-returns/closeout-a05'
    entries = []
    for name in ['experiment-records.tar.gz', 'MANIFEST.json']:
        path = root / name
        blob_name = prefix + '/' + name
        blob = container.get_blob_client(blob_name)
        # Never overwrite an unknown or different existing object.
        if blob.exists():
            assert blob.get_blob_properties().size == path.stat().st_size
            assert read_back_sha256(blob) == sha(path.read_bytes())
            entry = {'blob': blob_name, 'bytes': path.stat().st_size, 'sha256': sha(path.read_bytes()), 'reused': True}
        else:
            entry = upload_file(container, path, blob_name)
            entry['reused'] = False
        assert entry['bytes'] == path.stat().st_size and entry['sha256'] == sha(path.read_bytes())
        # Verify fresh content even when the approved uploader reused its metadata receipt.
        assert blob.get_blob_properties().size == entry['bytes'] and read_back_sha256(blob) == entry['sha256']
        entry['url_without_credentials'] = public_url(blob)
        entry['full_remote_sha_readback'] = True
        entries.append(entry)
        with (root / 'upload-progress.jsonl').open('a') as log:
            log.write(json.dumps(entry) + '\n')
    blob = container.get_blob_client(prefix + '/experiment-records.tar.gz')
    downloaded = blob.download_blob(max_concurrency=1).readall()
    assert len(downloaded) == len(archive_data) and sha(downloaded) == cfg['archive_sha256']
    reopened = verify_archive(downloaded, manifest)
    assert reopened == local
    return {'status': 'passed', 'experiment': ID, 'scientific_commit': HEAD, 'source_commit': manifest['source_commit'], 'scope': manifest['scope'], 'technical_closeout_complete': True, 'scientific_primary_gates_passed': False, 'container': 'data', 'prefix': prefix, 'objects': entries, 'archive_reopen': reopened, 'checkpoint_payloads_reuploaded': False, 'hf_uploaded': False, 'at': datetime.datetime.now(datetime.timezone.utc).isoformat()}


def main():
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    root = Path(sys.argv[1]).resolve()
    cfg = json.loads((root / 'config.json').read_text())
    repo = Path(cfg['repo'])
    assert subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip() == HEAD
    assert not subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True).strip()
    for rel, digest in cfg['code_sources'].items():
        assert sha((repo / rel).read_bytes()) == digest
    assert sha(Path(__file__).read_bytes()) == cfg['uploader_sha256']
    sys.path.insert(0, str(repo / 'devtools'))
    from checkpoint_return import upload_file, read_back_sha256
    from fetch_azure_assets import container_from_env
    from api_errors import public_error
    from op_secrets import load_secrets
    try:
        with (root / 'started.json').open('x') as out:
            json.dump({'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'scientific_commit': HEAD, 'source_commit': cfg['source_commit'], 'phase': 'artifact-return'}, out)
            out.write('\n')
        token_path = Path(cfg['token_file'])
        assert token_path.stat().st_mode & 0o777 == 0o600
        os.environ['VLM_OP_TOKEN_FILE'] = str(token_path)
        os.environ['VLM_OP'] = cfg['op_binary']
        os.environ['VLM_OP_ENV_FILE'] = str(repo / 'devtools' / 'runner-secrets.env')
        os.environ.pop('AZURE_SAS_TOKEN', None)
        assert load_secrets(['AZURE_SAS_TOKEN']) == ['AZURE_SAS_TOKEN']
        result = return_snapshot(container_from_env(), root, cfg, upload_file, read_back_sha256)
        with (root / 'return-validation.json').open('x') as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write('\n')
        print(json.dumps({'status': 'passed', 'objects': len(result['objects']), 'files': result['archive_reopen']['files']}))
    except BaseException as error:
        result = dict(status='failed', error=public_error(error), frames=[dict(file=Path(f.filename).name, line=f.lineno, function=f.name) for f in traceback.extract_tb(error.__traceback__)])
        with (root / 'error-public.json').open('x') as out:
            json.dump(result, out, indent=2)
            out.write('\n')
        raise SystemExit(2)


if __name__ == '__main__':
    main()
