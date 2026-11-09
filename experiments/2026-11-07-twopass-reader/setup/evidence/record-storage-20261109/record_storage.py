"""Lossless storage of public documentation copies; never modify launch inputs."""
import gzip
import hashlib
from pathlib import Path

GZIP_OVER = 256 << 10


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_record(path):
    path = Path(path)
    archived = path.with_name(path.name + '.gz')
    assert not path.is_symlink() and not archived.is_symlink()
    assert not (path.exists() and archived.exists()), 'Ambiguous raw and archived record'
    if path.exists():
        assert path.is_file()
        return path.read_bytes(), path
    assert path.suffix != '.gz' and archived.is_file(), 'Missing public record'
    return gzip.decompress(archived.read_bytes()), archived


def preserve(source, target):
    source, target = Path(source), Path(target)
    assert source.is_file() and not source.is_symlink()
    raw = source.read_bytes()
    target.parent.mkdir(parents=True, exist_ok=True)
    archived = target.with_name(target.name + '.gz')
    if target.exists() or archived.exists():
        found, stored = read_record(target)
        assert found == raw, 'Existing frozen documentation record differs'
    else:
        compress = target.suffix in ('.json', '.jsonl') and len(raw) > GZIP_OVER
        stored = archived if compress else target
        payload = gzip.compress(raw, mtime=0) if compress else raw
        with stored.open('xb') as out:
            out.write(payload)
        found, actual = read_record(target)
        assert found == raw and actual == stored
    payload = stored.read_bytes()
    return dict(bytes=len(raw), sha256=digest(raw), source=str(source),
                stored_name=stored.name, stored_bytes=len(payload),
                stored_sha256=digest(payload), compression='gzip' if stored == archived else None)


def verify(path, identity):
    raw, stored = read_record(path)
    assert len(raw) == identity['bytes'] and digest(raw) == identity['sha256']
    if 'stored_sha256' in identity:
        payload = stored.read_bytes()
        assert stored.name == identity['stored_name']
        assert len(payload) == identity['stored_bytes'] and digest(payload) == identity['stored_sha256']
    return raw
