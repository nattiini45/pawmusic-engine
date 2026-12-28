"""Write a file so that an interruption leaves the complete old one or the complete new one.

An existing file is written where it is, so it keeps who may use it and every name that leads to it.
Before it is touched, its old and new contents go into a restore record beside it, or under
~/.pawmusic/restore when its folder takes no new files. The writer holds the record until the file is
complete. A record nobody holds is left from an interrupted save, and restore() puts the old contents back.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from publication import NO_LOCKING

RECORD = ".paw-restore-"
KEPT = ".paw-kept-"
_MAGIC = b"PAWRESTORE1\n"
_BINARY = getattr(os, "O_BINARY", 0)
_WAIT_S = 10.0
_LOCK_AT = 1 << 30  # far past any record, so the Windows lock never sits on bytes that are read or cut
_FULL = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
_NO_NEW_FILES = {errno.EACCES, errno.EPERM, errno.EROFS}
_REPLACE_WAIT_S = 2.0  # how long Windows may keep refusing a rename while another program reads the file


def _elsewhere() -> Path:
    return Path(os.environ.get("PAWMUSIC_RESTORE_DIR") or Path.home() / ".pawmusic" / "restore")


def _record_name(text: str) -> str:
    return RECORD + hashlib.sha256(os.fsencode(os.path.normcase(text))).hexdigest()[:24]


def _records(target: Path) -> tuple[Path, Path]:
    return target.with_name(_record_name(target.name)), _elsewhere() / _record_name(str(target))


def _read(fd: int) -> bytes:
    os.lseek(fd, 0, os.SEEK_SET)
    return b"".join(iter(lambda: os.read(fd, 1 << 20), b""))


def _write_at(fd: int, offset: int, data: bytes) -> None:
    os.lseek(fd, offset, os.SEEK_SET)
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def _overwrite(fd: int, data: bytes) -> None:
    """Grow the file first, so a full disk stops the write before any old byte is touched."""
    size = os.fstat(fd).st_size
    if len(data) > size:
        _write_at(fd, size, data[size:])
    _write_at(fd, 0, data[:size])
    os.ftruncate(fd, len(data))
    os.fsync(fd)


def _sync_folder(folder: Path) -> None:
    if os.name == "nt":
        return
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _forget(path: Path) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def flush(path: Path) -> None:
    """Put a file that is already written on the drive. A file that cannot be opened for it is left as it is."""
    try:
        fd = os.open(path, (os.O_RDWR if os.name == "nt" else os.O_RDONLY) | _BINARY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_folder(folder: Path) -> None:
    """Put a folder's new and removed names on the drive, where the system allows it (Windows does not)."""
    _sync_folder(folder)


def make_folders(folder: Path) -> None:
    """mkdir -p whose new entries are on the drive too."""
    missing = []
    while not folder.exists() and folder != folder.parent:
        missing.append(folder)
        folder = folder.parent
    for made in reversed(missing):
        made.mkdir(exist_ok=True)
        _sync_folder(made.parent)


def _rename(source: Path, target: Path) -> None:
    deadline = time.monotonic() + _REPLACE_WAIT_S
    pause = 0.01
    while True:
        try:
            os.replace(source, target)
            break
        except PermissionError:
            # A virus scanner or another reader holds the target for a moment on Windows.
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
            time.sleep(pause)
            pause = min(pause * 2, 0.2)
    if os.name == "nt":
        # No folder can be flushed there. Flushing the renamed file commits NTFS's log up to the rename.
        try:
            flush(target)
        except OSError:
            pass
    else:
        _sync_folder(target.parent)


def move(source: Path, target: Path) -> None:
    """Rename a file that is already on the drive over target. It needs no free space."""
    _rename(source, target)


def publish(written: Path, target: Path) -> None:
    """Rename a finished file over target, so a power cut leaves the old file or the new one, whole."""
    flush(written)
    _rename(written, target)


def replace(path: Path, data: bytes) -> None:
    """Give path new contents as a whole new file that is on the drive when this returns.

    A reader, a killed process or a power cut sees the old contents or the new, never a part.
    """
    make_folders(path.parent)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(data)
                out.flush()
                os.fsync(out.fileno())
        except OSError as exc:
            raise _left_untouched(exc, path)
        _rename(tmp, path)
    finally:
        _forget(tmp)


def _lock(fd: int) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, _LOCK_AT, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        # A drive with no file locking at all cannot tell a live save from a dead one. ENOLCK can pass.
        return exc.errno in NO_LOCKING and exc.errno != errno.ENOLCK and os.name != "nt"
    return True


def _release(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        try:
            os.lseek(fd, _LOCK_AT, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    os.close(fd)


def _hold(path: Path, flags: int) -> int | None:
    """Open and lock a record. None when its writer still holds it after the wait."""
    deadline = time.monotonic() + _WAIT_S
    while True:
        fd = os.open(path, os.O_RDWR | _BINARY | flags, 0o600)
        try:
            if _lock(fd):
                # Removed or replaced while we waited for it: take the one there now.
                if os.name == "nt" or os.path.samestat(os.fstat(fd), os.stat(path)):
                    return fd
                _release(fd)
            else:
                os.close(fd)
        except FileNotFoundError:
            _release(fd)
        except BaseException:
            os.close(fd)
            raise
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.02)


def _discard(fd: int, path: Path) -> None:
    """Empty a held record, so it says nothing even where it cannot be removed, and let it go."""
    try:
        os.ftruncate(fd, 0)
    except OSError:
        _release(fd)
        return
    if os.name == "nt":  # an open file cannot be removed there
        _release(fd)
        _forget(path)
    else:
        _forget(path)
        _release(fd)


def _set_aside(fd: int, record: Path) -> None:
    """The file was replaced or removed since its save broke off. Keep the old contents rather than lose them."""
    _release(fd)
    os.replace(record, record.with_name(KEPT + record.name[len(RECORD):]))


def _parse(blob: bytes) -> tuple[Path, bytes, bytes] | None:
    """The target, old and new contents of a whole record. A part-written one never touched its target."""
    if not blob.startswith(_MAGIC):
        return None
    end = blob.find(b"\n", len(_MAGIC))
    try:
        head = json.loads(blob[len(_MAGIC):end])
        old_size, new_size = int(head["old"][0]), int(head["new"][0])
        old = blob[end + 1:end + 1 + old_size]
        new = blob[end + 1 + old_size:]
        if (end < 0 or len(old) != old_size or len(new) != new_size
                or hashlib.sha256(old).hexdigest() != head["old"][1]
                or hashlib.sha256(new).hexdigest() != head["new"][1]):
            return None
        return Path(head["target"]), old, new
    except (ValueError, KeyError, TypeError, IndexError):
        return None


def _cut_short(now: bytes, old: bytes, new: bytes) -> bool:
    """Whether these bytes can be a save of new over old that stopped on the way.

    Such a file is no shorter than both and no longer than both, and each byte is the old one, the new
    one, or a zero the drive never filled. A different file put under the name is none of that.
    """
    if not min(len(old), len(new)) <= len(now) <= max(len(old), len(new)):
        return False
    return all(byte == 0 or (i < len(old) and byte == old[i]) or (i < len(new) and byte == new[i])
               for i, byte in enumerate(now))


def _settle(fd: int, record: Path) -> bool:
    """Act on a held record. True when it can go, False when it must stay for the person."""
    found = _parse(_read(fd))
    if found is None:
        return True
    written_to, old, new = found
    # A record beside its file moves with the song folder; one elsewhere names the whole path.
    target = written_to if record.parent == _elsewhere() else record.with_name(written_to.name)
    try:
        now = target.read_bytes()
    except FileNotFoundError:
        return False
    if now in (old, new):
        return True
    if not _cut_short(now, old, new):
        return False
    try:
        out = os.open(target, os.O_RDWR | _BINARY)
        try:
            # Judge and restore the same open file, so one renamed over it meanwhile is never written into.
            now = _read(out)
            if now in (old, new):
                return True
            if not _cut_short(now, old, new):
                return False
            _overwrite(out, old)
            if os.name != "nt" and not os.path.samestat(os.fstat(out), os.stat(target)):
                return False
        finally:
            os.close(out)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise OSError(exc.errno, f"An earlier save of this file was interrupted and it could not be restored "
                                 f"({exc.strerror}). Close other programs using it, check that it can be written "
                                 f"and that the drive has space, then try again. The old contents are kept in "
                                 f"{record}", str(target)) from exc
    print(f"Restored {target.name}: an earlier save of it was interrupted.", file=sys.stderr)
    return True


def _recover(record: Path) -> None:
    try:
        fd = _hold(record, 0)
    except (FileNotFoundError, PermissionError):  # gone meanwhile, or another account's
        return
    if fd is None:
        return
    try:
        done = _settle(fd, record)
    except BaseException:
        _release(fd)
        raise
    if done:
        _discard(fd, record)
        return
    try:
        _set_aside(fd, record)
    except OSError:  # the record stays; a save of this file refuses until it can be set aside
        pass


def restore(path: Path) -> None:
    """Finish with an interrupted save of this file. Costs two look-ups when there is none."""
    for record in _records(Path(os.path.realpath(path))):
        if os.path.lexists(record):
            _recover(record)


def restore_under(root: Path, folders) -> None:
    """restore() for every interrupted save in a song: its folder, those given, and records kept elsewhere."""
    for folder in {Path(root), *map(Path, folders)}:
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        for name in names:
            if name.startswith(RECORD):
                _recover(folder / name)
    try:
        names = os.listdir(_elsewhere())
    except OSError:
        return
    inside = Path(os.path.realpath(root))
    for name in names:
        if not name.startswith(RECORD):
            continue
        record = _elsewhere() / name
        try:
            _recover(record)
        except OSError as exc:  # another song's file must not stop this one from opening
            if Path(exc.filename or "").is_relative_to(inside):
                raise


def _take(target: Path, path: Path) -> tuple[int, Path]:
    """The held record a save of target writes into: beside it, or elsewhere when its folder takes none."""
    record, elsewhere = _records(target)
    try:
        held = _hold(record, os.O_CREAT)
    except OSError as exc:
        if exc.errno not in _NO_NEW_FILES:
            raise _left_untouched(exc, path)
        record = elsewhere
        record.parent.mkdir(parents=True, exist_ok=True)
        held = _hold(record, os.O_CREAT)
    if held is None:
        raise TimeoutError(f"Another PawMusic process is still saving {path}; nothing was changed.")
    return held, record


def rewrite(fd: int, path: Path, data: bytes) -> None:
    """Replace the contents of the regular file fd is open on, for reading and writing, under path."""
    target = Path(os.path.realpath(path))
    held, record = _take(target, path)
    try:
        settled = _settle(held, record)
    except BaseException:
        _release(held)  # it holds the only good copy
        raise
    if not settled:
        _set_aside(held, record)
        held, record = _take(target, path)
    try:
        old = _read(fd)
        head = json.dumps({"target": str(target), "old": [len(old), hashlib.sha256(old).hexdigest()],
                           "new": [len(data), hashlib.sha256(data).hexdigest()]}).encode("ascii")
        blob = _MAGIC + head + b"\n" + old + data
        os.ftruncate(held, 0)
        _write_at(held, 0, blob)
        os.fsync(held)
        _sync_folder(record.parent)
    except OSError as exc:
        _discard(held, record)
        raise _left_untouched(exc, path)
    except BaseException:
        _discard(held, record)
        raise
    try:
        _overwrite(fd, data)
    except BaseException as exc:
        try:
            _overwrite(fd, old)
        except OSError:
            _release(held)  # the record stays, and the next open restores from it
            raise exc
        _discard(held, record)
        if isinstance(exc, OSError):
            raise _left_untouched(exc, path)
        raise
    _discard(held, record)


def _left_untouched(exc: OSError, path: Path) -> OSError:
    if exc.errno not in _FULL:
        return exc
    return OSError(exc.errno, f"{exc.strerror}; the previous file was left untouched", str(path))


def create(target: Path, data: bytes, confirm) -> None:
    """Make a new file that appears whole or not at all, never in the place of one already there.

    confirm() runs once the contents are on the drive and may still refuse.
    """
    tmp = target.with_name(f".midi-{os.urandom(8).hex()}.tmp")  # short, so any target name fits
    try:
        out = tmp.open("xb")
    except OSError as exc:
        raise OSError(exc.errno, exc.strerror, str(target)) from exc
    try:
        with out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        confirm()
        try:
            os.link(tmp, target)
        except FileExistsError:
            raise
        except OSError:  # a drive without hard links; Windows refuses to rename onto a file, others do not
            if os.path.lexists(target):
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(target)) from None
            os.rename(tmp, target)
    finally:
        _forget(tmp)
    _sync_folder(target.parent)
