"""Disposable, checksummed outputs of offline mix stages."""
from __future__ import annotations

import contextlib
from contextlib import ExitStack
import contextvars
import errno
import hashlib
import json
import logging
import mmap
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

import numpy as np

import running_code


#: The least a song's mix cache may hold. A render that needs more for its own parts and one edit of
#: them takes more: see `session`.
MIN_BYTES = 2 * 1024**3
_MAGIC = b"PawMusic processed audio 1\n"
_HEADER_LIMIT = 32 * 1024**2
# Audio starts on this boundary, so that a mapped part can be computed with directly.
_ALIGN = 16
_CHUNK = 1 << 18
_log = logging.getLogger(__name__)
# While a render runs: what it used, path -> (bytes, kind), and the room it must leave on the disk.
_SESSION: contextvars.ContextVar[dict | None] = contextvars.ContextVar("paw_processed", default=None)
# A part of these kinds is made again by one edit; a track part only when its own track changes.
_EDITED_KINDS = ("return", "send", "printed", "master", "protection")


class NoRoom(Exception):
    """The disk can't keep a part beside what the render still has to write."""


def needed_bytes(used: dict) -> int:
    """What a render's own parts and one edit of them take."""
    total = sum(size for size, _ in used.values())
    edit = sum(size for size, kind in used.values() if kind in _EDITED_KINDS)
    edit += max((size for size, kind in used.values() if kind == "track"), default=0)
    return total + edit


@contextlib.contextmanager
def session(song_dir: Path):
    """One render's parts. Nothing it used is dropped while it runs, and after it the cache is trimmed
    to what it needed and one edit of it, or MIN_BYTES if that is more, parts of earlier versions first."""
    state = {"used": {}, "reserve": 0}
    token = _SESSION.set(state)
    try:
        yield state
    finally:
        _SESSION.reset(token)
        used = state["used"]
        if used:
            prune(song_dir, max(MIN_BYTES, needed_bytes(used)), keep=used)


def reserve(size: int) -> None:
    """The room the running render's own files still need on the disk: parts give way to it."""
    state = _SESSION.get()
    if state:
        state["reserve"] = int(size)


def forget() -> None:
    """Drop the parts the running render has used: with no room for the rest, they would only take it."""
    state = _SESSION.get()
    for path in list(state["used"] if state else ()):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            continue
        del state["used"][path]


def _note(path: Path, size: int, kind: str) -> None:
    state = _SESSION.get()
    if state:
        state["used"][path] = (size, kind)


def digest(value) -> str:
    """Object order can affect the order in which signals are summed."""
    return hashlib.sha256(json.dumps(value, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _directory(song_dir: Path) -> Path | None:
    directory = Path(song_dir) / ".paw_cache" / "processed"
    try:
        if directory.resolve() == Path(song_dir).resolve() / ".paw_cache" / "processed":
            return directory
    except (OSError, RuntimeError) as exc:
        _log.debug("Cannot resolve the mix cache: %s", type(exc).__name__)
    return None


def _mapped(source, offset: int, count: int, frames: int) -> list:
    """The arrays of an open part, over the file itself and read-only, so they take no memory of their own."""
    mapped = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
    return [np.frombuffer(mapped, "<f4", frames * 2, offset + i * frames * 8).reshape(frames, 2) for i in range(count)]


def _update(checksum, samples) -> None:
    for lo in range(0, len(samples), _CHUNK):
        checksum.update(np.ascontiguousarray(samples[lo:lo + _CHUNK]))


def load(song_dir: Path, key: str, frames: int, counts: tuple[int, ...], kind: str = "part"):
    directory = _directory(song_dir)
    if directory is None:
        return None
    path = directory / (key + ".pcm")
    try:
        if path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as source:
            if source.read(len(_MAGIC)) != _MAGIC:
                return None
            header = source.readline(_HEADER_LIMIT)
            info = json.loads(header)
            checksum = hashlib.sha256(header)
            count = info["count"]
            if info["key"] != key or count not in counts or info["frames"] != frames:
                return None
            offset = source.tell()
            size = offset + count * frames * 8 + checksum.digest_size
            if size != os.fstat(source.fileno()).st_size:
                return None
            audio = _mapped(source, offset, count, frames) if count * frames else [np.empty((0, 2), "<f4")] * count
            for samples in audio:
                _update(checksum, samples)
            source.seek(size - checksum.digest_size)
            if source.read(checksum.digest_size) != checksum.digest():
                return None
        os.utime(path)
        _note(path, size, kind)
        return info["data"], audio
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return None


def _room(song_dir: Path, directory: Path, size: int) -> bool:
    """Whether the disk holds `size` more bytes beside what the running render still needs; parts of
    earlier versions are dropped to make room."""
    state = _SESSION.get() or {"used": {}, "reserve": 0}
    wanted = size + state["reserve"]
    where = directory
    while not where.exists() and where != where.parent:
        where = where.parent
    short = wanted - shutil.disk_usage(where).free
    if short <= 0:
        return True
    entries = list(_entries(song_dir))
    held = sum(info.st_size for _, info in entries)
    _discard(entries, max(0, held - short), set(state["used"]))
    return shutil.disk_usage(where).free >= wanted


def save(song_dir: Path, key: str, data: dict, audio: list, kind: str = "part", must_fit: bool = False) -> list | None:
    """Keep the parts, and give them back mapped from the file, or None when they could not be kept.
    With `must_fit`, a disk without room for them raises NoRoom instead."""
    directory = _directory(song_dir)
    if directory is None or running_code.changed():
        return None
    path = directory / (key + ".pcm")
    try:
        info = {"key": key, "frames": len(audio[0]), "count": len(audio), "data": data}
        text = json.dumps(info, allow_nan=False, separators=(",", ":")).encode()
        header = text + b" " * (-(len(_MAGIC) + len(text) + 1) % _ALIGN) + b"\n"
        checksum = hashlib.sha256(header)
        offset = len(_MAGIC) + len(header)
        size = offset + checksum.digest_size + sum(a.nbytes for a in audio)
        if len(header) >= _HEADER_LIMIT:
            return None
        if path.is_symlink() or (path.exists() and not path.is_file()):
            return None
        if path.exists():
            with path.open("rb") as previous:
                if previous.read(len(_MAGIC)) != _MAGIC:
                    return None
        directory.mkdir(parents=True, exist_ok=True)
        if not _room(song_dir, directory, size):
            if must_fit:
                raise NoRoom
            return None
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=key + ".", suffix=".part")
        try:
            with os.fdopen(fd, "wb") as dest:
                dest.write(_MAGIC)
                dest.write(header)
                for a in audio:
                    for lo in range(0, len(a), _CHUNK):
                        samples = np.ascontiguousarray(a[lo:lo + _CHUNK], dtype="<f4")
                        checksum.update(samples)
                        dest.write(samples)
                dest.write(checksum.digest())
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
        _note(path, size, kind)
        with path.open("rb") as source:
            return _mapped(source, offset, len(audio), info["frames"]) if info["frames"] else list(audio)
    except (OSError, ValueError) as exc:
        if must_fit and getattr(exc, "errno", None) == errno.ENOSPC:
            raise NoRoom from exc
        _log.debug("Cannot save a mix cache entry: %s", type(exc).__name__)
        return None


def _entries(song_dir: Path):
    directory = _directory(song_dir)
    if directory is None:
        return
    for path in directory.glob("*"):
        part = re.fullmatch(r"[0-9a-f]{64}\.[\w-]+\.part", path.name)
        if not (part or re.fullmatch(r"[0-9a-f]{64}\.pcm", path.name)):
            continue
        try:
            if path.is_symlink() or not path.is_file():
                continue
            info = path.stat()
            if info.st_nlink != 1 or (part and time.time() - info.st_mtime < 86400):
                continue
            with path.open("rb") as source:
                if source.read(len(_MAGIC)) != _MAGIC:
                    continue
            yield path, info
        except OSError:
            continue


def _discard(entries, max_bytes, pinned):
    overflow = sum(info.st_size for _, info in entries if info.st_nlink == 1) - max_bytes
    freed = 0
    for path, info in sorted(entries, key=lambda item: item[1].st_mtime_ns):
        linked = info.st_nlink > 1
        abandoned = path.suffix == ".part" and path.parent.name == "processed"
        if path in pinned or (not linked and freed >= overflow and not abandoned):
            continue
        try:
            current = path.lstat()
            if (current.st_mtime_ns != info.st_mtime_ns or current.st_nlink != info.st_nlink
                    or not os.path.samestat(info, current)):
                continue
            path.unlink()
            if not linked:
                freed += info.st_size
            if path.suffix == ".wav" and path.parent.name == ".paw_cache":
                notes = path.with_suffix(".warnings")
                if not notes.is_symlink():
                    notes.unlink(missing_ok=True)
        except OSError as exc:
            _log.debug("Cannot remove a cached file: %s", type(exc).__name__)
    return freed


def prune(song_dir: Path, max_bytes: int = MIN_BYTES, keep=()) -> int:
    """Discard the least recently used entries, never one in `keep`. Never touch a linked or unmarked file.
    While a render runs nothing is dropped here: it trims when it ends."""
    if _SESSION.get():
        return 0
    try:
        return _discard(list(_entries(song_dir)), max_bytes, set(keep))
    except OSError:
        return 0


def _running(pid):
    if os.name == "nt":
        import _winapi

        try:
            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
        except OSError as exc:
            return exc.winerror != 87
        try:
            return _winapi.WaitForSingleObject(handle, 0) != _winapi.WAIT_OBJECT_0
        finally:
            _winapi.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _playing(folder):
    """Studio can request more ranges long after its print worker has exited."""
    pinned = set()
    for path in folder.glob("playing-*.json"):
        match = re.fullmatch(r"playing-([1-9][0-9]{0,9})-[a-f0-9-]{36}\.json", path.name)
        if not match or path.is_symlink() or not path.is_file():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("type") != "PawMusic Follow streams 1":
            continue
        if not _running(int(match[1])):
            path.unlink(missing_ok=True)
            continue
        pinned.update(folder / "song" / ".paw_cache" / name for name in record["files"])
    return pinned


def _prints(root):
    import daw
    import project

    for path in (root / ".paw_cache").glob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        info = path.stat()
        if path.suffix == ".wav" and daw._is_cache_entry(path):
            yield path, info
        elif re.fullmatch(r"sound_[a-f0-9]{16}\.f32", path.name) and path.stem[6:] == project.file_sha256(path)[:16]:
            yield path, info


def _copies(root, song, follow):
    """Source material in a private mirror, not the original or the kept version."""
    import project

    for here, dirs, names in os.walk(root):
        folder = Path(here)
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("renders", "exports")
                   and (folder / d).resolve() == folder / d]
        for name in names:
            path = folder / name
            if name.startswith(".") or path.is_symlink() or not path.is_file():
                continue
            info = path.stat()
            if info.st_nlink != 1:
                continue
            digest = project.file_sha256(path)
            for original in (follow / "blobs" / digest, song / path.relative_to(root)):
                if (original.resolve() == original and original.is_file() and original.stat().st_size == info.st_size
                        and project.file_sha256(original) == digest):
                    yield path, info
                    break


def prune_follow(song_dir: Path, max_bytes: int) -> int:
    """Share one allowance across idle comparison copies. Skip a running print;
    an unneeded mirror link also goes, but freeing that name saves no bytes."""
    import project

    song = Path(song_dir).resolve()
    follow = song / ".pawmusic" / "follow"
    entries, pinned = [], set()
    with ExitStack() as locks:
        for folder in (follow / "live", follow / "render"):
            root = folder / "song"
            cache = root / ".paw_cache"
            lock = folder / project.SONG_LOCK
            try:
                if not root.is_dir() or cache.resolve() != cache or lock.resolve() != lock:
                    continue
                fd = project._lock_file(folder, time.monotonic())
                locks.callback(project._unlock, fd)
                pinned.update(_playing(folder))
                entries.extend([*_prints(root), *_entries(root), *_copies(root, song, follow)])
            except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError):
                continue
        return _discard(entries, max_bytes, pinned)
