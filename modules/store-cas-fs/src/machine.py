"""store@1: content-addressed files on local disk, and the step cache."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from contextlib import contextmanager


class Store:
    def __init__(self, state_dir):
        self.objects = os.path.join(state_dir, "store", "objects")
        self.cache = os.path.join(state_dir, "store", "cache")
        self.work = os.path.join(state_dir, "work")
        for path in (self.objects, self.cache, self.work):
            os.makedirs(path, exist_ok=True)

    def put(self, path, type, props=None):
        digest = _sha256(path)
        fmt = os.path.splitext(path)[1].lstrip(".").lower() or "bin"
        fmt = "jpeg" if fmt == "jpg" else fmt
        folder = os.path.join(self.objects, digest[:2])
        target = os.path.join(folder, f"{digest}.{fmt}")
        if os.path.exists(target):
            # Dedup hit: verify the existing object's digest before reusing it, so a corrupted
            # object is never silently served in place of the requested content.
            actual = _sha256_file(target)
            if actual == digest:
                return {"hash": f"sha256:{digest}", "type": type, "format": fmt, "path": target,
                        "props": props or {}}
            # The existing object is corrupted or unreadable: rewrite it from source.
            # _staged replaces atomically, so readers never see a partial object.
        os.makedirs(folder, exist_ok=True)
        with _staged(target) as tmp:
            shutil.copyfile(path, tmp)
            # Verify the exact bytes being published match the expected digest,
            # so put never publishes bytes different from the ones it hashed.
            actual = _sha256_file(tmp)
            if actual != digest:
                exc = RuntimeError(f"source {path} changed during copy")
                exc.error = {"code": "store.corrupt", "message": str(exc), "where": "", "fix": ""}
                raise exc
        return {"hash": f"sha256:{digest}", "type": type, "format": fmt, "path": target, "props": props or {}}

    def export(self, ref, dest):
        # Verify the object's contents against its recorded digest before copying,
        # so corrupted objects are never silently exported.
        expected = _expected_digest(ref)
        if expected is None:
            exc = RuntimeError("ref has an invalid recorded digest")
            exc.error = {"code": "store.corrupt", "message": str(exc), "where": "", "fix": ""}
            raise exc

        if os.path.isdir(dest):
            dest = os.path.join(dest, os.path.basename(ref["path"]))
        target_path = _resolve_output_target(dest)
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)

        # Stream-verify and copy in a single pass: the source is read once, its
        # SHA-256 is computed as bytes are written to the staging file. This
        # eliminates the verify-then-copy TOCTOU window where the source could
        # be modified between the hash check and the copy. If the digest does
        # not match, the staged temp directory is cleaned up and the existing
        # destination is left untouched.
        with _staged(target_path) as tmp:
            actual = _hash_and_copy(ref["path"], tmp)
            if actual != expected:
                exc = RuntimeError(f"object {ref['path']} does not match its recorded digest")
                exc.error = {"code": "store.corrupt", "message": str(exc), "where": "", "fix": ""}
                raise exc
            if os.path.exists(target_path):
                try:
                    shutil.copymode(target_path, tmp)
                except OSError:
                    pass
        return dest

    def workspace(self):
        return tempfile.mkdtemp(dir=self.work)

    def cache_get(self, key):
        try:
            with open(self._cache_path(key), encoding="utf-8") as f:
                outputs = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        if not isinstance(outputs, dict):
            return None
        # A cache entry is only valid while every object it points to still exists inside our store
        # and its contents match the recorded SHA-256 digest. Any mismatch is treated as a miss:
        # the executor regenerates through the normal miss path, preserving unrelated entries.
        objects = Path(self.objects).resolve()
        # Per-call dedup of verification work: if several refs point to the same
        # object, hash it once. The value is (expected_hex, ok); a mismatch in
        # expected digests for the same path means the entry is corrupt.
        _verified = {}
        for ref in outputs.values():
            if not isinstance(ref, dict):
                return None
            path_str = ref.get("path")
            if not isinstance(path_str, str):
                return None
            path = Path(path_str).resolve()
            if not path.is_relative_to(objects) or not path.is_file():
                return None
            expected = _expected_digest(ref)
            if expected is None:
                _verified[path_str] = (None, False)
                return None
            # The object path must be named after its digest: {digest}.{fmt}.
            if path.stem != expected:
                _verified[path_str] = (expected, False)
                return None
            prev = _verified.get(path_str)
            if prev is not None:
                prev_expected, prev_ok = prev
                if not prev_ok or prev_expected != expected:
                    return None
                continue
            actual = _sha256_file(path)
            ok = actual is not None and actual == expected
            _verified[path_str] = (expected, ok)
            if not ok:
                return None
        return outputs

    def cache_put(self, key, outputs):
        with _staged(self._cache_path(key)) as tmp, open(tmp, "w", encoding="utf-8") as f:
            json.dump(outputs, f)

    def _cache_path(self, key):
        return os.path.join(self.cache, f"{key}.json")


def _resolve_output_target(path):
    if os.path.islink(path):
        try:
            os.stat(path)
        except FileNotFoundError:
            pass
        return os.path.realpath(path)
    return path


@contextmanager
def _staged(path):
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(path)), prefix=".cw-tmp-") as folder:
        tmp = os.path.join(folder, "data")
        yield tmp
        os.replace(tmp, path)


def _sha256(path):
    digest = _sha256_file(path)
    if digest is None:
        raise OSError(f"cannot read {path}")
    return digest


def _sha256_file(path):
    """Return the SHA-256 hex digest of a file using bounded 1 MiB reads, or None if unreadable."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _hash_and_copy(src, dst):
    """Read src once, computing SHA-256 and writing every byte to dst.

    Returns the computed hex digest. The exported bytes are therefore guaranteed
    to match the returned digest because both are derived from the same read.
    """
    h = hashlib.sha256()
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        for chunk in iter(lambda: fsrc.read(1 << 20), b""):
            h.update(chunk)
            fdst.write(chunk)
    return h.hexdigest()


def _valid_digest(hash_str):
    """True if hash_str is a 'sha256:<64 lowercase hex>' digest."""
    if not isinstance(hash_str, str) or not hash_str.startswith("sha256:"):
        return False
    hex_part = hash_str[7:]
    return len(hex_part) == 64 and all(c in "0123456789abcdef" for c in hex_part)


def _expected_digest(ref):
    """Return the expected hex digest from a ref, or None if the recorded digest is invalid."""
    if not isinstance(ref, dict):
        return None
    recorded = ref.get("hash")
    if not _valid_digest(recorded):
        return None
    return recorded.split(":", 1)[1]


def create(config, deps):
    return Store(config["state_dir"])
