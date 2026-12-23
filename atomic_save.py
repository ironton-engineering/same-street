"""Publish complete save directories on the target Linux machine."""
import ctypes
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def _sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def staged_save(destination, *, allowed):
    """Keep the old directory in place until all writes and integrity checks succeed.

    Use a sibling directory so that a single rename commits all files, even when
    replacing an existing non-empty save. Fail closed on unsupported filesystems.
    """
    target = Path(destination).absolute()
    if target.name in ("", ".", "..") or target == Path.cwd():
        raise ValueError(f"Expected a dedicated save directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise ValueError(f"Refusing to replace a symbolic link: {target}")
    if target.exists():
        for entry in target.rglob("*"):
            if entry.is_symlink() or not allowed(entry.relative_to(target)):
                raise ValueError(f"Unrelated file in save directory: {entry}")
    with TemporaryDirectory(dir=target.parent, prefix=f".{target.name}-") as tmp:
        stage = Path(tmp)
        yield stage
        for root, _, files in os.walk(stage, topdown=False):
            for name in files:
                p = Path(root) / name
                if p.suffix == ".npz":
                    with ZipFile(p) as data:
                        if data.testzip() is not None:
                            raise ValueError(f"Corrupt array file: {p}")
                elif p.suffix == ".json":
                    json.loads(p.read_text(encoding="utf-8"))
                _sync(p)
            _sync(root)
        if target.exists():
            exchange = ctypes.CDLL(None, use_errno=True).renameat2
            # AT_FDCWD, RENAME_EXCHANGE. TemporaryDirectory now owns the old save.
            if exchange(-100, os.fsencode(stage), -100, os.fsencode(target), 2):
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), str(target))
        else:
            stage.rename(target)
        _sync(target.parent)


def memory_file(path):
    return len(path.parts) == 1 and (
        path.name in {"sky.npz", "edits.json"} or
        (path.match("kf_*.npz") and path.stem[3:].isdigit())
    )
