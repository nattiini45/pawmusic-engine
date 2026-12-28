"""Big arrays that live in files instead of memory, and the folders that hold a render's working files.

A 60-track, 10-minute song has some 14 GB of stems. Mapped into files, the system writes back and
drops what does not fit, so the same samples are computed on an 8 GB machine.
"""
from __future__ import annotations

import contextlib
import contextvars
import errno
import math
import mmap
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time

import numpy as np

# Smaller arrays stay in memory.
FLOOR = 32 * 1024**2
_OWNER = ".owner"
# An owner file is locked before anything is written into it. A folder without a written one is being made
# at this moment, or was never claimed; it is left this long.
_UNCLAIMED_S = 3600.0

_current: contextvars.ContextVar["_Run | None"] = contextvars.ContextVar("paw_scratch", default=None)


def _lock(handle) -> bool:
    """Take an exclusive lock on an open file without waiting; False when another process holds it."""
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False  # held by another process, or no locking here: never taken for abandoned
    return True


def sweep(parent: Path, prefix: str) -> None:
    """Remove the folders under `parent` named `prefix`… that a stopped process left behind."""
    try:
        found = [p for p in parent.iterdir() if p.name.startswith(prefix) and p.is_dir() and not p.is_symlink()]
    except OSError:
        return
    for folder in found:
        try:
            owner = folder / _OWNER
            if owner.is_file() and not owner.is_symlink() and owner.stat().st_size:
                with owner.open("r+b") as handle:
                    if not _lock(handle):
                        continue
            elif time.time() - folder.stat().st_mtime < _UNCLAIMED_S:
                continue
            shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            continue


@contextlib.contextmanager
def owned(parent: Path, prefix: str):
    """A new folder under `parent` that says while this process lives that it is in use."""
    parent.mkdir(parents=True, exist_ok=True)
    sweep(parent, prefix)
    folder = Path(tempfile.mkdtemp(dir=parent, prefix=prefix))
    try:
        with (folder / _OWNER).open("w+b") as handle:
            locked = _lock(handle)
            if locked:
                handle.write(b"1")
                handle.flush()
            yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        if folder.is_dir():  # Windows keeps a file that is still open: the next sweep takes the folder
            with contextlib.suppress(OSError):
                (folder / _OWNER).write_bytes(b"1")


class _Run:
    """One render's folder, made when its first big array is."""

    def __init__(self, parent: Path):
        self.parent, self._lock, self._owned, self._folder = parent, threading.Lock(), None, None

    def folder(self) -> Path:
        with self._lock:
            if self._folder is None:
                self._owned = owned(self.parent, "run-")
                self._folder = self._owned.__enter__()
            return self._folder

    def close(self) -> None:
        if self._owned is not None:
            self._owned.__exit__(None, None, None)


@contextlib.contextmanager
def use(song_dir: Path):
    """While inside, `empty` gives big arrays files under the song's cache folder."""
    run = _Run(Path(song_dir) / ".paw_cache" / "scratch")
    token = _current.set(run)
    try:
        yield
    finally:
        _current.reset(token)
        run.close()


def empty(shape, dtype=np.float32) -> np.ndarray:
    """np.empty, in a file when the array is big and a render's scratch folder is open."""
    run = _current.get()
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    size = math.prod(shape) * np.dtype(dtype).itemsize
    if run is None or size < FLOOR or size == 0:
        return np.empty(shape, dtype)
    fd, name = tempfile.mkstemp(dir=run.folder(), suffix=".map")
    try:
        # The room is taken now: a full disk is an error here, not a crash at a later write.
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(fd, 0, size)
        else:
            os.ftruncate(fd, size)
        mapped = mmap.mmap(fd, size)
    except OSError as exc:
        os.close(fd)
        fd = None
        os.unlink(name)
        if exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) == 112:
            raise RuntimeError(f"The disk is full: the render needs {size / 1e9:.1f} GB more beside the song "
                               "for its working files. Free some space and render again.") from exc
        raise
    finally:
        if fd is not None:
            os.close(fd)
    if os.name != "nt":
        os.unlink(name)  # the room is freed when the last array over it goes
    return np.frombuffer(mapped, dtype).reshape(shape)
