"""Git-versioned song project state, memory, and cryptographic track locks.

Songs always live outside the PawMusic checkout directory. Every song folder
holds ``song.json`` (canonical state), ``memory.md`` (producer notes),
``midi/``, ``stems/``, ``takes/``, ``renders/``, and its own Git repository.
"""

from __future__ import annotations

import argparse
import copy
import errno
import functools
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess as sp
from child_process import run_child
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import uuid4
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import plugin_print
import timing
from layout import ROOT
import plugin_paths
from plugin_paths import engine_to_save
from publication import NO_LOCKING
import history
import recordings
import safe_save

SCHEMA_VERSION = 1
# A song holding something an older PawMusic would leave out of the sound is saved as this, so that copy
# refuses it instead. Songs without such content stay SCHEMA_VERSION, readable everywhere.
NEWER_SCHEMA_VERSION = 3
# The newest sound revision (engine/CONTRACT.md, "Sound revisions"); the core's `SOUND`.
SOUND_REVISION = 3
# The revision from which built-in instruments play their current version.
INSTRUMENT_SOUND = 3
# From this revision an export tells printed built-in tools the song's tempo, metre and automation,
# and a loop export cuts recordings and held notes at the loop end.
EXPORT_SOUND = 3
_NEWER_CLIP_KEYS = ("tune", "notes", "stretch", "harmonies", "pitch_line", "stretch_line", "words", "level",
                    "fade_in_shape", "fade_out_shape", "repair", "print")
SONG_GITIGNORE = """.paw_cache/
renders/
.pawmusic/
recordings/
*.tmp
"""
TRACK_KINDS = ("midi", "stem")
HISTORY_DIR = ".paw_cache/undo"
HISTORY_LIMIT = 100
_EDIT_ROOT = ContextVar("song_edit", default=None)
PENDING = HISTORY_DIR + "/pending.json"  # a change of several files that is not complete yet
NOTICES = HISTORY_DIR + "/notices.json"
NOTICES_READ = HISTORY_DIR + "/notices-read.json"  # the ids the musician has pressed OK on
WRITING = HISTORY_DIR + "/writing.json"  # who is replacing a file right now, should the process stop there
SONG_LOCK = ".paw_cache/song.lock"
SONG_LOCK_TIMEOUT_S = 10.0


class SongBusyError(TimeoutError):
    """Another process kept the song's write lock for longer than an edit may wait."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write_text_lf(path: Path, text: str) -> None:
    safe_save.replace(path, text.encode("utf-8"))


def _write_json(path: Path, data: Any) -> None:
    _write_text_lf(path, json.dumps(data, indent=2, sort_keys=False) + "\n")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_bytes(path: Path, data: bytes) -> None:
    safe_save.replace(path, data)


publish = safe_save.publish  # for a writer that made its file beside the one it replaces


# ---- one writer per song across processes ---------------------------------

_HELD: dict[str, dict[str, Any]] = {}
_HELD_GUARD = threading.Lock()


def _try_lock(fd: int) -> bool:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError as exc:
        if exc.errno not in NO_LOCKING:
            raise
        if exc.errno == errno.ENOLCK:
            # Unlike a missing feature, this can pass, and others may hold locks meanwhile.
            raise SongBusyError("The drive could not lock the song (no locks available); nothing was changed. "
                                "Try again, or work on a copy on a local drive.") from exc
        print("Warning: this drive has no file locking. Do not edit one song from two programs at once.",
              file=sys.stderr)
    return True


def _unlock(fd: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError as exc:
                if exc.errno not in NO_LOCKING:
                    raise
    finally:
        os.close(fd)


def _lock_file(root: Path, deadline: float) -> int:
    path = root / SONG_LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    pause = 0.002
    while True:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            taken = _try_lock(fd)
        except BaseException:
            os.close(fd)
            raise
        if taken:
            # A lock file deleted and recreated meanwhile is another file: lock the current one.
            if os.name == "nt" or os.path.samestat(os.fstat(fd), os.stat(path)):
                return fd
            _unlock(fd)
            continue
        os.close(fd)
        if time.monotonic() >= deadline:
            raise SongBusyError(f"Another PawMusic process is still saving {root.name}; nothing was changed.")
        time.sleep(pause)
        pause = min(pause * 2, 0.01)


def _holds_song_lock(root: Path) -> bool:
    held = _HELD.get(str(root.resolve()))
    return bool(held and held["depth"] and held["owner"] == threading.get_ident())


@contextmanager
def song_edit(song_dir: Path, wait: bool = True):
    """Hold the song's write lock for one whole read-modify-write.

    Studio, connected agents, the CLI and jobs run in separate processes and each saves the
    song it read. Every writer of song.json, its MIDI and its undo history takes this lock, so
    an edit always starts from the last saved song and lands as its own undo step. Re-entering
    it in the same thread is free; the operating system releases it when the process ends.

    Whoever takes it first finishes with a change that was interrupted, so every writer starts from a
    whole song. wait=False raises SongBusyError at once instead of waiting for another writer.
    """
    root = Path(song_dir).resolve()
    patience = SONG_LOCK_TIMEOUT_S if wait else 0.0
    deadline = time.monotonic() + patience
    with _HELD_GUARD:
        held = _HELD.setdefault(str(root), {"thread": threading.RLock(), "depth": 0, "fd": None, "owner": None})
    if not held["thread"].acquire(timeout=patience):
        raise SongBusyError(f"Another edit in this process is still saving {root.name}; nothing was changed.")
    try:
        if held["depth"] == 0:
            held["fd"] = _lock_file(root, deadline)
            held["owner"] = threading.get_ident()
        held["depth"] += 1
        try:
            if held["depth"] == 1:
                _recover(root)
            yield root
        finally:
            held["depth"] -= 1
            if held["depth"] == 0:
                fd, held["fd"] = held["fd"], None
                _unlock(fd)
    finally:
        held["thread"].release()


def _song_write(fn):
    """Run a project mutator, whose first argument is the song folder, under the song's write lock."""

    first = next(iter(inspect.signature(fn).parameters))

    @functools.wraps(fn)
    def locked(*args, **kwargs):
        if not args and first not in kwargs:
            return fn(**kwargs)  # fails as the function itself would
        song_dir = args[0] if args else kwargs[first]
        # Only the first save starts from no song. Any other edit of a folder without one fails
        # before the lock file, which would leave the folder no longer empty.
        path = song_json_path(Path(song_dir))
        _finish_interrupted(Path(song_dir))
        if fn.__name__ != "save_song" and not path.is_file():
            raise FileNotFoundError(f"Not a PawMusic song directory (missing {path})")
        with song_edit(song_dir):
            return fn(*args, **kwargs)

    return locked


# ---- what the person or agent is told ------------------------------------

_UNSAVED_NOTICES: dict[str, list[dict[str, str]]] = {}
_NOTICE_LIMIT = 20
_NOTICE_DAYS = 7


def _stored_notices(root: Path) -> list[dict[str, str]]:
    try:
        rows = json.loads((root / NOTICES).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [row for row in rows if isinstance(row, dict) and row.get("id")] if isinstance(rows, list) else []


def _notice(root: Path, kind: str, text: str) -> None:
    """Say that something happened to the song. Studio, project.status and the CLI repeat it."""
    print(f"PawMusic ({root.name}): {text}", file=sys.stderr)
    key = str(root.resolve())
    rows = _stored_notices(root) + _UNSAVED_NOTICES.get(key, [])
    if rows and rows[-1].get("text") == text:
        return
    row = {"id": uuid4().hex[:12], "at": _now_iso(), "kind": kind, "text": text}
    try:
        _write_json(root / NOTICES, (rows + [row])[-_NOTICE_LIMIT:])
        _UNSAVED_NOTICES.pop(key, None)
    except OSError:  # a full or read-only drive: keep it for as long as this process runs
        _UNSAVED_NOTICES.setdefault(key, []).append(row)


def notices(song_dir: Path) -> list[dict[str, str]]:
    """What happened to this song in the last week that nobody asked for."""
    root = Path(song_dir).resolve()
    since = datetime.fromtimestamp(time.time() - _NOTICE_DAYS * 86400, timezone.utc).isoformat()
    rows = _stored_notices(root) + _UNSAVED_NOTICES.get(str(root), [])
    return [row for row in rows if str(row.get("at", "")) >= since]


def _read_ids(root: Path) -> list[str]:
    try:
        ids = json.loads((root / NOTICES_READ).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [item for item in ids if isinstance(item, str)] if isinstance(ids, list) else []


@_song_write
def read_notices(song_dir: Path, ids: list[str]) -> None:
    """The musician pressed OK: these are not shown again, after a reload or in another window."""
    root = Path(song_dir).resolve()
    known = _read_ids(root)
    _write_json(root / NOTICES_READ, (known + [item for item in ids if item not in known])[-100:])


def _keep_aside(root: Path, path: Path, name: str) -> Path:
    """Move a file that cannot be trusted out of the way, without losing it."""
    folder = root / HISTORY_DIR / "damaged"
    safe_save.make_folders(folder)
    kept = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}-{name}"
    os.replace(path, kept)
    safe_save.sync_folder(folder)
    safe_save.sync_folder(path.parent)
    return kept


def _learns_plugins(fn):
    """Load, before the song's lock is taken, any plug-in whose knobs the change names for the first time."""

    @functools.wraps(fn)
    def learning(*args, **kwargs):
        plugin_print.learn({key: kwargs[key] for key in ("engine", "fx") if isinstance(kwargs.get(key), (dict, list))})
        return fn(*args, **kwargs)

    return learning


# ---- undo / redo journal -------------------------------------------------


class HistoryDamaged(RuntimeError):
    """An undo file is missing or does not hold what its name says."""


_INTACT: set[tuple[str, int, int]] = set()  # blobs read and found whole by this process


def _journal_path(root: Path) -> Path:
    return root / HISTORY_DIR / "journal.json"


def _read_waiting(path: Path) -> bytes:
    """Read a file another program may hold for a moment (a Windows virus scanner, a backup)."""
    deadline = time.monotonic() + 2.0
    while True:
        try:
            return path.read_bytes()
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def _journal_load(root: Path) -> dict[str, Any] | None:
    """The undo index, or None when there is none. A damaged one is set aside and reported.

    A file that merely cannot be read now is an error, never a reason to start a new history.
    """
    path = _journal_path(root)
    if not path.is_file():
        return None
    try:
        raw = _read_waiting(path)
    except FileNotFoundError:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
        states = data["states"]
        if not isinstance(states, list) or not all(
                isinstance(s, dict) and isinstance(s.get("midi") or {}, dict) and isinstance(s.get("notes") or {}, dict)
                for s in states):
            raise ValueError("not an undo index")
        int(data.get("index", 0))
    except (ValueError, KeyError, TypeError, AttributeError):
        _keep_aside(root, path, "journal.json")
        _notice(root, "history_damaged",
                "The undo index of this song was damaged. It was set aside in .paw_cache/undo/damaged "
                "and a new history starts here, so earlier Undo steps are not offered. The song itself is unchanged.")
        return None
    return data


def _journal_save(root: Path, journal: dict[str, Any]) -> None:
    _write_json(_journal_path(root), journal)


def _blob_path(root: Path, sha: str) -> Path:
    return root / HISTORY_DIR / "blobs" / sha


def _intact(path: Path, sha: str) -> bool:
    try:
        info = path.stat()
    except FileNotFoundError:
        return False
    key = (str(path), info.st_size, info.st_mtime_ns)
    if key in _INTACT:
        return True
    if file_sha256(path) != sha:
        return False
    _INTACT.add(key)
    return True


def _store_blob(root: Path, data: bytes) -> str:
    """Keep data under its hash. A file already under that name is believed only after reading it."""
    sha = hashlib.sha256(data).hexdigest()
    dest = _blob_path(root, sha)
    if not _intact(dest, sha):
        if dest.is_file():
            _keep_aside(root, dest, sha)
            _notice(root, "history_damaged", "A damaged undo file was set aside and written again.")
        safe_save.replace(dest, data)
    return sha


def _read_blob(root: Path, sha: str) -> bytes:
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("Invalid history hash")
    path = _blob_path(root, sha)
    if not path.is_file():
        raise HistoryDamaged(f"History blob missing: {sha}")
    data = _read_waiting(path)
    if hashlib.sha256(data).hexdigest() != sha:
        _keep_aside(root, path, sha)
        _notice(root, "history_damaged", "A damaged undo file was set aside in .paw_cache/undo/damaged.")
        raise HistoryDamaged(f"History blob damaged: {sha}")
    return data


@functools.lru_cache(maxsize=16)  # asked several times for one save; a large song.json is slow to parse
def _named_midi(root: Path, song_bytes: bytes | None) -> frozenset[str]:
    """The note files the song's tracks play, wherever in the song folder they are."""
    try:
        tracks = list(json.loads(song_bytes)["tracks"].values())
    except (ValueError, KeyError, TypeError, AttributeError):
        return frozenset()
    base = root.resolve()
    out = set()
    for track in tracks:
        source = track.get("source") if isinstance(track, dict) else None
        if not isinstance(source, str) or not source:
            continue
        if track.get("kind") != "midi" and not source.lower().endswith((".mid", ".midi")):
            continue
        path = (base / source).resolve()
        if path.is_relative_to(base):
            out.add(path.relative_to(base).as_posix())
    return frozenset(out)


def _midi_files(root: Path, song_bytes: bytes | None = None) -> dict[str, bytes]:
    """Every note file of the song: those in midi/ and those its tracks name elsewhere.

    song_bytes is the song.json that names them; without it, the one on disk.
    """
    if song_bytes is None and song_json_path(root).is_file():
        song_bytes = song_json_path(root).read_bytes()
    folder = root / "midi"
    out: dict[str, bytes] = {}
    if folder.is_dir():
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".mid", ".midi"):
                out[p.relative_to(root).as_posix()] = p.read_bytes()
    for rel in sorted(_named_midi(root, song_bytes) - out.keys()):
        if (root / rel).is_file():
            out[rel] = (root / rel).read_bytes()
    return out


def song_stamp(root: Path, song_bytes: bytes, midi: dict[str, bytes]) -> str:
    """A fingerprint of what an edit and Undo change: song.json and every note file."""
    digest = hashlib.sha256()
    digest.update(b"song.json\0")
    digest.update(song_bytes)
    inside = sorted((rel for rel in midi if rel.startswith("midi/")), key=lambda name: root / name)
    for rel in inside + sorted(rel for rel in midi if not rel.startswith("midi/")):
        digest.update(b"\0" + rel.encode("utf-8") + b"\0")
        digest.update(midi[rel])
    return digest.hexdigest()[:16]


def _capture_state(root: Path, song_bytes: bytes | None, label: str = "") -> dict[str, Any]:
    stored = {rel: _store_blob(root, data) for rel, data in _midi_files(root, song_bytes).items()}
    state = {
        "label": label or "",
        "created": _now_iso(),
        "song": _store_blob(root, song_bytes) if song_bytes is not None else None,
        "midi": {rel: sha for rel, sha in stored.items() if rel.startswith("midi/")},
    }
    # Kept apart: the version before reads "midi" and refuses a path outside midi/ there.
    elsewhere = {rel: sha for rel, sha in stored.items() if not rel.startswith("midi/")}
    if elsewhere:
        state["notes"] = elsewhere
    return state


def _note_files(state: dict[str, Any]) -> dict[str, str]:
    """Every note file a history state holds, in midi/ or elsewhere in the song."""
    return {**(state.get("midi") or {}), **(state.get("notes") or {})}


def _state_equal(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    if not a or not b:
        return False
    return all(a.get(k, {}) == b.get(k, {}) for k in ("song", "midi", "notes", "audio"))


def _disk_state_matches(root: Path, state: dict[str, Any] | None) -> bool:
    path = song_json_path(root)
    song_bytes = path.read_bytes() if path.is_file() else None
    if state is None:
        return song_bytes is None and not _midi_files(root, song_bytes)
    song_sha = state.get("song")
    if song_sha is None:
        if song_bytes is not None:
            return False
    elif song_bytes is None or hashlib.sha256(song_bytes).hexdigest() != song_sha:
        return False
    midi = _midi_files(root, song_bytes)
    hashes = {rel: hashlib.sha256(data).hexdigest() for rel, data in midi.items()}
    for rel, sha in [*state.get("audio", {}).items(), *state.get("extra", {}).items()]:
        src = resolve_song_asset(root, rel)
        if not src.is_file() or file_sha256(src) != sha:
            return False
    # A state written before notes outside midi/ were followed says nothing about them.
    listed = _note_files(state)
    return {rel: sha for rel, sha in hashes.items() if rel.startswith("midi/") or rel in listed} == listed


def _adopt_named(root: Path, state: dict[str, Any], song_bytes: bytes | None) -> bool:
    """A history written before notes outside midi/ were followed lacks them. Before the first change,
    the current step takes them as they are, so that change can be taken back."""
    if song_bytes is None or state.get("song") != hashlib.sha256(song_bytes).hexdigest():
        return False
    missing = [rel for rel in _named_midi(root, song_bytes)
               if not rel.startswith("midi/") and rel not in _note_files(state) and (root / rel).is_file()]
    for rel in missing:
        state.setdefault("notes", {})[rel] = _store_blob(root, (root / rel).read_bytes())
    return bool(missing)


def _restorable(root: Path, state: dict[str, Any]) -> None:
    """Make sure the current step's undo files are whole, from the files on disk that match it."""
    files = {sha: root / rel for rel, sha in _note_files(state).items()}
    files.update({sha: resolve_song_asset(root, rel) for rel, sha in state.get("audio", {}).items()})
    if state.get("song") is not None:
        files[state["song"]] = song_json_path(root)
    for sha, path in files.items():
        if not _intact(_blob_path(root, sha), sha) and path.is_file():
            _store_blob(root, path.read_bytes())


def _digest_of(song_sha: str | None, notes: dict[str, str]) -> str:
    """One name for what an edit and Undo change: song.json and the note files."""
    return hashlib.sha256(json.dumps([song_sha, sorted(notes.items())]).encode("utf-8")).hexdigest()


def _state_digest(state: dict[str, Any]) -> str:
    return _digest_of(state.get("song"), _note_files(state))


def _disk_digest(root: Path) -> str:
    path = song_json_path(root)
    song_bytes = path.read_bytes() if path.is_file() else None
    return _digest_of(hashlib.sha256(song_bytes).hexdigest() if song_bytes is not None else None,
                      {rel: hashlib.sha256(data).hexdigest() for rel, data in _midi_files(root, song_bytes).items()})


@functools.lru_cache(maxsize=4)  # each edit compares with the state the one before it left
def _parsed_song(root: Path, sha: str) -> dict[str, Any]:
    return json.loads(_read_blob(root, sha).decode("utf-8"))


def _step_line(root: Path, n: int, old: dict[str, Any], new: dict[str, Any], by: dict[str, str], label: str,
               kind: str = "edit", targets=None, more: list | None = None) -> dict[str, Any]:
    """The log's line for going from one state to another: the parts that differ, and whose change it is."""
    songs, files = [], []
    for state in (old, new):
        songs.append(_named_only(root, _parsed_song(root, state["song"])) if state.get("song") is not None else {})
        files.append({("file", rel): sha for rel, sha in _note_files(state).items()})
    for rel in set(old.get("audio") or {}) & set(new.get("audio") or {}):
        files[0][("audio", rel)], files[1][("audio", rel)] = old["audio"][rel], new["audio"][rel]
    parts = history.diff(songs[0], files[0], songs[1], files[1]) + (more or [])
    return history.step(root, n, kind, by, label or history.label_of(parts, songs[1]), parts, targets,
                        [old.get("song"), new.get("song")], _state_digest(new))


_EARLIER = {"kind": "earlier"}


def _convert_history(root: Path, states: list[dict[str, Any]], index: int) -> int:
    """A history from before steps had names, a list of whole songs, as steps. What it could redo stays
    undone. Returns the number of the last step."""
    lines: list[dict[str, Any]] = []
    made: dict[int, int] = {}
    n = 0
    for i in range(1, len(states)):
        try:
            line = _step_line(root, n + 1, states[i - 1], states[i], _EARLIER, states[i].get("label") or "")
        except (history.Damaged, HistoryDamaged, ValueError, OSError):
            lines, made, n = [], {}, 0  # nothing before a damaged step can be offered
            continue
        n += 1
        made[i] = n
        lines.append(line)
    for i in range(len(states) - 1, index, -1):
        if i not in made:
            break
        n += 1
        label = "Undo of " + lines[made[i] - 1]["label"]
        lines.append(_step_line(root, n, states[i], states[i - 1], _EARLIER, label, "undo", [made[i]]))
    if lines:
        history.append(root, lines)
    return n


def _settle_history(root: Path, journal: dict[str, Any], states: list, index: int) -> tuple[list, int, int]:
    """Bring the step log and the undo index into line: convert an older history, keep or forget a step
    whose edit did not finish, and note a change an older PawMusic made meanwhile."""
    committed = journal.get("steps")
    newest = history.last(root)
    if isinstance(committed, int):
        if newest is None or newest["n"] <= committed:
            return states, index, committed
        lines = history.load(root)
        unfinished = [line for line in lines if line["n"] > committed]
        if unfinished[-1].get("to") == _disk_digest(root):  # the song was written, only the index was not
            path = song_json_path(root)
            states = states[: index + 1] + [_capture_state(root, path.read_bytes(), unfinished[-1].get("label") or "")]
            index, committed = len(states) - 1, unfinished[-1]["n"]
            _journal_save(root, {"version": 1, "index": index, "states": states, "steps": committed})
        else:
            history.keep(root, [line for line in lines if line["n"] <= committed])
        return states, index, committed
    if newest is None:
        return states, index, _convert_history(root, states, index)
    current = states[index] if index >= 0 else None
    if current is not None and newest.get("to") != _state_digest(current):
        known = next((state for state in reversed(states) if _state_digest(state) == newest.get("to")), None)
        by = {"kind": "outside"}
        if known is not None:
            line = _step_line(root, newest["n"] + 1, known, current, by, "")
        else:
            line = history.step(root, newest["n"] + 1, "gap", by, "A change that was not recorded", [],
                                song=[None, current.get("song")], to=_state_digest(current))
        history.append(root, [line])
        return states, index, line["n"]
    return states, index, newest["n"]


def _stopped_writer(root: Path) -> dict[str, Any]:
    """Who is replacing a file, or was when its process stopped, and the state that started from."""
    try:
        found = json.loads((root / WRITING).read_bytes())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _forget_writer(root: Path) -> None:
    try:
        (root / WRITING).unlink(missing_ok=True)
    except OSError:
        pass  # it names the state from before, so it says nothing about a later one


def _journal_ensure_current(root: Path, by: dict[str, str] | None = None, label: str = "") -> dict[str, Any]:
    """Make the journal's current entry match what is on disk, recording any unrecorded change. Such a
    change is another program's, unless the caller names whose it is."""
    journal = _journal_load(root)
    path = song_json_path(root)
    song_bytes = path.read_bytes() if path.is_file() else None
    if journal is None:
        states: list[dict[str, Any]] = []
        if song_bytes is not None:
            states.append(_capture_state(root, song_bytes))
        newest = history.last(root)
        journal = {"version": 1, "index": len(states) - 1, "states": states, "steps": newest["n"] if newest else 0}
        _journal_save(root, journal)
        return journal
    states = list(journal.get("states") or [])
    index = int(journal.get("index", len(states) - 1))
    if index < 0 or index >= len(states):
        index = len(states) - 1
    current = states[index] if index >= 0 else None
    adopted = bool(current) and _adopt_named(root, current, song_bytes)
    states, index, steps = _settle_history(root, journal, states, index)
    current = states[index] if index >= 0 else None
    journal = {"version": 1, "index": index, "states": states, "steps": steps}
    writing = _stopped_writer(root)
    if not _disk_state_matches(root, current):
        if by is None and current is not None and writing.get("from") == _state_digest(current):
            by, label = history.clean_actor(writing.get("by")), label or str(writing.get("label") or "")
        _journal_save(root, journal)
        _journal_append(root, _capture_state(root, song_bytes, label), by=by or {"kind": "outside"}, label=label)
        _forget_writer(root)  # only now is it recorded whose change that was
        journal = _journal_load(root)
    else:
        if adopted or journal["steps"] != (_journal_load(root) or {}).get("steps"):
            _journal_save(root, journal)
        if current:
            _restorable(root, current)
    return journal


_STEP_GROUP: ContextVar[str | None] = ContextVar("step_group", default=None)


@contextmanager
def one_step(group: str):
    """Edits made inside blocks that name the same group, one after another, share one undo step.

    Trying one starting point after another is one decision: Undo returns to what was there before
    the first. Any other edit, or an Undo, ends the run."""
    token = _STEP_GROUP.set(group)
    try:
        yield
    finally:
        _STEP_GROUP.reset(token)


def _forget_old_songs(root: Path, dropped: list, kept: list) -> None:
    """Delete the whole-song copies of states that fell off the undo index; the log holds their changes.
    Every 200th step keeps its copy, so a damaged line never costs more than that."""
    wanted = {state.get("song") for state in kept}
    for state in dropped:
        sha = state.get("song")
        if sha and sha not in wanted and (state.get("step") or 1) % 200:
            try:
                _blob_path(root, sha).unlink()
            except OSError:
                pass


def _drop_line(root: Path, n: int) -> None:
    """Take a run's earlier step out of the log, once the step that replaces it is recorded."""
    history.keep(root, [line for line in history.load(root) if line["n"] != n])


def _journal_append(root: Path, state: dict[str, Any], change: str | None = None, *,
                    by: dict[str, str] | None = None, label: str = "", kind: str = "edit", targets=None,
                    more: list | None = None, restart: bool = False, write=None) -> None:
    """Record going from the current state to this one, as a step of the log and in the undo index.

    ``write`` saves the files in between, after the step is noted and before the index says it happened.
    ``restart`` leaves only this state in the index, which is what an older PawMusic offers to Undo.
    """
    journal = _journal_load(root) or {"version": 1, "index": -1, "states": []}
    states = list(journal.get("states") or [])
    index = int(journal.get("index", len(states) - 1))
    states = states[: index + 1] if 0 <= index < len(states) else []
    steps = journal.get("steps")
    if not isinstance(steps, int):
        newest = history.last(root)
        steps = newest["n"] if newest else 0
    group = _STEP_GROUP.get() if kind == "edit" and not (targets or more or restart) else None
    run = None  # the step of the run this edit goes on with, which the new one replaces
    if group:
        state = {**state, "group": group}
        newest = history.last(root)
        if (len(states) > 1 and states[-1].get("group") == group and newest and newest["n"] == states[-1].get("step")
                and history.same_writer(newest["by"], by or history.actor())):
            run = newest["n"]
            states.pop()
    if states and _state_equal(states[-1], state) and not (targets or more or restart):
        if write:
            write()
        if run is not None:  # back where the run started: no step at all
            _journal_save(root, {"version": 1, "index": len(states) - 1, "states": states, "steps": steps,
                                 **({"tx": change} if change else {})})
            _drop_line(root, run)
        return
    if states:
        steps += 1
        history.append(root, [_step_line(root, steps, states[-1], state, by or history.actor(), label, kind,
                                         targets, more)])
        state["step"] = steps
    if write:
        write()
    dropped = []
    states.append(state)
    if restart:
        states = [state]
    if len(states) > HISTORY_LIMIT:
        dropped, states = states[:-HISTORY_LIMIT], states[-HISTORY_LIMIT:]
    journal = {"version": 1, "index": len(states) - 1, "states": states, "steps": steps}
    if change:
        journal["tx"] = change  # the mark that the change of this id is complete
    _journal_save(root, journal)
    if run is not None:
        _drop_line(root, run)
    _forget_old_songs(root, dropped, states)


def _history_missing(root: Path, exc: Exception) -> None:
    """The edit is on the drive; only its undo step could not be written. That is not a failed edit."""
    reason = getattr(exc, "strerror", None) or str(exc) or type(exc).__name__
    _notice(root, "history_missing",
            f"Your last change is saved, but Undo has no step for it ({reason}). "
            "Free some space or close other programs using the song; the next change records a step again.")


def _ensure_initial_journal(root: Path) -> None:
    path = _journal_path(root)
    try:
        if path.is_file():
            with path.open("rb") as file:  # a cut-off index does not end as a written one does
                file.seek(max(0, path.stat().st_size - 2))
                if file.read() == b"}\n":
                    return
        with song_edit(root):
            if _journal_load(root) is not None:
                return
            state = _capture_state(root, song_json_path(root).read_bytes())
            newest = history.last(root)
            _journal_save(root, {"version": 1, "index": 0, "states": [state],
                                 "steps": newest["n"] if newest else 0})
    except OSError as exc:
        # Read-only songs can still be auditioned. Surface the missing undo history.
        import warnings
        warnings.warn(f"Could not initialize song history: {exc}", RuntimeWarning, stacklevel=2)


# ---- a change of several files is whole or taken back ---------------------
#
# Before the first file changes, the state to go back to is written down (pending.json). The change is
# complete when the undo index carries its id. A record found without that mark belongs to a process
# that stopped on the way, and the next writer of the song takes the change back.


def _staged_state(root: Path, state: dict[str, Any]) -> dict[Path, bytes]:
    """The files of a state, all read and checked before a single one is changed."""
    song_sha = state.get("song")
    song_bytes = _read_blob(root, song_sha) if song_sha is not None else None
    named = _named_midi(root, song_bytes)
    staged: dict[Path, bytes] = {}
    for rel, sha in _note_files(state).items():
        parts = Path(rel).parts if isinstance(rel, str) else ()
        if not parts or ".." in parts or not (rel.startswith("midi/") or rel in named):
            raise ValueError(f"Invalid journal path: {rel!r}")
        if rel in named or Path(rel).suffix.lower() in (".mid", ".midi"):
            staged[resolve_song_asset(root, rel)] = _read_blob(root, sha)
    for path, sha in _extra_files(root, state):
        staged[path] = _read_blob(root, sha)
    if song_bytes is not None:
        tracks = json.loads(song_bytes)["tracks"].values()
        stems = {name for t in tracks for name in ((t["source"],) if t["kind"] == "stem" else ()) + tuple(own_sources(t))}
        for rel, sha in state.get("audio", {}).items():
            if rel not in stems:
                raise ValueError("Unexpected history audio source")
            staged[resolve_song_asset(root, rel)] = _read_blob(root, sha)
        staged[song_json_path(root).resolve()] = song_bytes  # last: it names the others
    return staged


def _restore_state(root: Path, state: dict[str, Any], staged: dict[Path, bytes] | None = None) -> None:
    staged = _staged_state(root, state) if staged is None else staged
    for path, data in staged.items():
        if not path.is_file() or path.read_bytes() != data:
            _write_bytes(path, data)
    target = _note_files(state)
    folder = root / "midi"
    if folder.is_dir():
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".mid", ".midi") and p.relative_to(root).as_posix() not in target:
                resolve_song_asset(root, p.relative_to(root).as_posix()).unlink()
                safe_save.sync_folder(p.parent)


def _put_back(root: Path, state: dict[str, Any]) -> None:
    """Restore a state to take a change back, with no room left on the drive too.

    Where a file cannot be written, its undo file is moved into place, which takes no space (files with
    the same content share it until one is saved again). History gets its copy again now if there is
    room, and otherwise before the next edit changes anything.
    """
    try:
        _restore_state(root, state)
        return
    except OSError as exc:
        failed = exc
    files = [(resolve_song_asset(root, rel), sha) for rel, sha in _note_files(state).items()]
    files += [(resolve_song_asset(root, rel), sha) for rel, sha in state.get("audio", {}).items()]
    files += _extra_files(root, state)
    if state.get("song") is not None:
        files.append((song_json_path(root), state["song"]))
    files = [(path, sha) for path, sha in files if not (path.is_file() and file_sha256(path) == sha)]
    for number, (path, sha) in enumerate(files):
        blob = _blob_path(root, sha)
        if not _intact(blob, sha):
            raise failed
        path.parent.mkdir(parents=True, exist_ok=True)
        if any(other == sha for _, other in files[number + 1:]):
            spare = path.with_name(f".{path.name}.{uuid4().hex[:8]}.tmp")
            os.link(blob, spare)
            safe_save.move(spare, path)
            continue
        safe_save.move(blob, path)
        try:
            _write_bytes(blob, path.read_bytes())
        except OSError:
            pass
    _restore_state(root, state, {})  # what is left is removing files the state does not have


def _with_files_of(root: Path, current: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    """current, holding also what is on disk under the names only target writes, so it can be put back.

    Those are listed as "extra": the song in current may not name them any more.
    """
    held = set(_note_files(current)) | set(current.get("audio") or {})
    extra = {rel: _store_blob(root, resolve_song_asset(root, rel).read_bytes())
             for rel in [*_note_files(target), *(target.get("audio") or {})]
             if rel not in held and resolve_song_asset(root, rel).is_file()}
    return {**current, "extra": extra} if extra else current


def _extra_files(root: Path, state: dict[str, Any]) -> list[tuple[Path, str]]:
    """Where the files of a state's "extra" go. Only inside the song, never its own records or song.json."""
    files = []
    for rel, sha in (state.get("extra") or {}).items():
        path = resolve_song_asset(root, rel)
        parts = [part.casefold() for part in path.relative_to(root.resolve()).parts]
        if parts[0] in (".git", ".paw_cache") or parts == ["song.json"]:
            raise ValueError(f"Invalid journal path: {rel!r}")
        files.append((path, sha))
    return files


def _forget_pending(root: Path) -> None:
    try:
        (root / PENDING).unlink()
    except OSError:
        pass  # the mark in the undo index, or a song that already matches, settles it at the next open


@contextmanager
def _all_or_nothing(root: Path, label: str, current: dict[str, Any], before: dict[str, Any] | None = None,
                    take_back=None, **more):
    """Change several files so that they all change or none does. The block ends by writing the undo
    index with the id it is given; take_back(record) restores the song if it does not get there."""
    record = {"id": uuid4().hex, "label": label, "journal": current, "before": before or current, **more}
    _write_json(root / PENDING, record)
    take_back = take_back or (lambda record: _put_back(root, record["before"]))
    try:
        yield record["id"]
    except BaseException:
        try:
            take_back(record)
        except BaseException as again:
            _notice(root, "change_unfinished",
                    f"'{label}' failed part way and could not be taken back yet ({getattr(again, 'strerror', None) or again}). "
                    "Close other programs using the song and free some space; it is taken back before the next change.")
        else:
            _forget_pending(root)
        raise
    _forget_pending(root)


def _recover(root: Path) -> None:
    """Take back a change whose process stopped before it was complete. Runs under the song's lock."""
    path = root / PENDING
    if not path.is_file():
        return
    try:
        record = json.loads(_read_waiting(path))
        change, label, current, before = record["id"], record["label"], record["journal"], record["before"]
    except (ValueError, KeyError, TypeError):
        _keep_aside(root, path, "pending.json")
        _notice(root, "change_unfinished", "A change was interrupted and its record is unreadable. "
                "Check the song; Undo holds the states before.")
        return
    safe_save.restore_under(root, [root / "midi"])
    journal = _journal_load(root)
    if journal is not None:
        if journal.get("tx") == change:
            _forget_pending(root)
            return
        index = int(journal.get("index", -1))
        states = journal["states"]
        if not (0 <= index < len(states) and _state_equal(states[index], current)):
            _keep_aside(root, path, "pending.json")
            _notice(root, "change_unfinished", f"'{label}' was interrupted, and the song was changed again "
                    "afterwards, so it was left as it is. Check the song; Undo holds the states before.")
            return
    if "switch" in record:
        _switch_back(root, record)
    elif _disk_state_matches(root, before):
        _forget_pending(root)
        return
    else:
        try:
            _keep_replaced(root, before)
            _put_back(root, before)
        except HistoryDamaged as exc:
            _keep_aside(root, path, "pending.json")
            _notice(root, "change_unfinished", f"'{label}' was interrupted and cannot be taken back ({exc}). "
                    "Parts of it are in the song; check it.")
            return
    _forget_pending(root)
    _notice(root, "change_taken_back", f"'{label}' was interrupted before it was saved completely. "
            "It was taken back: the song is as it was before it.")


def _keep_replaced(root: Path, state: dict[str, Any]) -> None:
    """Keep a copy of every note file and song.json that taking a change back is about to replace."""
    keep = {rel: data for rel, data in _midi_files(root).items()
            if hashlib.sha256(data).hexdigest() != _note_files(state).get(rel)}
    if song_json_path(root).is_file():
        keep["song.json"] = song_json_path(root).read_bytes()
    folder = root / HISTORY_DIR / "damaged" / f"{time.strftime('%Y%m%d-%H%M%S')}-interrupted"
    for rel, data in keep.items():
        try:
            safe_save.replace(folder / rel.replace("/", "__"), data)
        except OSError:
            return  # no room for the copy: taking the change back matters more


def _finish_interrupted(root: Path) -> None:
    """At open: deal with an interrupted change, unless its writer is still at work."""
    if not os.path.lexists(root / PENDING):
        return
    try:
        with song_edit(root, wait=False):
            pass
    except SongBusyError:
        pass
    except (OSError, RuntimeError) as exc:
        _notice(root, "change_unfinished", "An interrupted change could not be taken back yet "
                f"({getattr(exc, 'strerror', None) or exc}). Close other programs using the song and open it again.")


@contextmanager
def edit_transaction(song_dir: Path, label: str, *, audio=()):
    """Keep a compound edit and any replaced source audio in one undo step."""
    root = Path(song_dir).resolve()
    if _EDIT_ROOT.get() == root:
        yield
        return
    with song_edit(root):
        journal = _journal_ensure_current(root)
        before = journal["states"][journal["index"]]

        def preserve(state):
            for rel in audio:
                path = resolve_song_asset(root, rel)
                state.setdefault("audio", {})[rel] = _store_blob(root, path.read_bytes())

        preserve(before)
        if audio:
            _journal_save(root, journal)
        token = _EDIT_ROOT.set(root)
        try:
            with _all_or_nothing(root, label, before) as change:
                yield
                after = _capture_state(root, song_json_path(root).read_bytes(), label)
                preserve(after)
                _journal_append(root, after, change, label=label)
        finally:
            _EDIT_ROOT.reset(token)


@contextmanager
def recorded(song_dir: Path, label: str):
    """An edit that replaces one file by itself: history first knows what was there, then records the
    result. Once the file is saved, a history that cannot be written does not fail the edit."""
    root = Path(song_dir).resolve()
    if _EDIT_ROOT.get() == root:
        yield
        return
    with song_edit(root):
        journal = _journal_ensure_current(root)
        head = journal["states"][journal["index"]]
        _write_json(root / WRITING, {"by": history.actor(), "label": label, "from": _state_digest(head)})
        try:
            yield
            try:
                record_state(root, label)
            except Exception as exc:
                _history_missing(root, exc)
        finally:
            _forget_writer(root)


def _position(root: Path, by: dict[str, str]) -> dict[str, Any]:
    """Where this writer's Undo and Redo stand."""
    lines = history.load(root)
    mine = history.undoable(lines, by)
    back, forward = len(mine), len(history.redoable(lines, by))
    return {"index": back, "total": back + forward + 1, "can_undo": back > 0, "can_redo": forward > 0,
            "next_undo": {"n": mine[-1]["n"], "label": mine[-1]["label"]} if mine else None}


def _state_response(root: Path, action: str, restored: bool) -> dict[str, Any]:
    return {"action": action, "restored": restored, **_position(root, history.actor()), "song": load_song(root)}


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("GIT_AUTHOR_NAME", "PawMusic Producer")
    env.setdefault("GIT_AUTHOR_EMAIL", "producer@pawmusic.local")
    env.setdefault("GIT_COMMITTER_NAME", "PawMusic Producer")
    env.setdefault("GIT_COMMITTER_EMAIL", "producer@pawmusic.local")
    # A credential or hook prompt must fail instead of blocking Studio forever.
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


GIT_TIMEOUT_S = 120.0
# A version that says it is saved is on the drive. Git does not flush its objects or refs by itself.
GIT_DURABLE = ("-c", "core.fsync=added,reference", "-c", "core.fsyncMethod=fsync")

# A song folder can come from someone else, and Git runs programs its folder's settings name. These are
# switched off for every call, and Git is not started at all in a folder whose own settings hold anything
# but what Git and PawMusic write there: a filter or an include cannot be switched off from outside.
GIT_OPTIONS = ("-c", "core.autocrlf=false", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=" + os.devnull,
               "-c", "log.showSignature=false", "-c", "commit.gpgSign=false")
_GIT_SETTINGS = {
    "core": {"repositoryformatversion", "filemode", "bare", "logallrefupdates", "symlinks", "ignorecase",
             "precomposeunicode", "autocrlf", "longpaths"},
    "extensions": {"objectformat", "refstorage"},
    "user": {"name", "email"},
}
# Deliberately narrower than Git's own syntax: one header or one setting to a line and no backslash, so
# nothing Git reads can hide from this.
_GIT_SETTING_LINE = re.compile(r"[ \t]*(?:\[([A-Za-z]+)\]|([A-Za-z][A-Za-z0-9-]*)(?:[ \t]*=[^\\]*)?|[#;].*)?[ \t]*")


class UnsafeSongRepository(ValueError):
    pass


def check_song_git(song_dir: Path) -> None:
    """Refuse to start Git in a folder that could make it run a program."""
    git_dir = Path(song_dir) / ".git"
    if not git_dir.is_dir() or (git_dir / "commondir").exists():
        raise UnsafeSongRepository("This song needs its own Git repository.")
    try:
        text = (git_dir / "config").read_bytes().removeprefix(b"\xef\xbb\xbf").decode("utf-8")
    except FileNotFoundError:
        return
    except (OSError, UnicodeDecodeError):
        raise UnsafeSongRepository("This song's Git settings cannot be read, so Studio will not run Git in it.") from None
    section = ""
    for number, line in enumerate(text.split("\n"), 1):
        match = _GIT_SETTING_LINE.fullmatch(line.removesuffix("\r"))
        header, key = (match.group(1), match.group(2)) if match else (None, None)
        if header:
            section = header.lower()
        if match and (not header or section in _GIT_SETTINGS) and (not key or key.lower() in _GIT_SETTINGS.get(section, ())):
            continue
        found = f"{section}.{key}" if key else f"line {number}"
        raise UnsafeSongRepository(
            f"This song's Git settings hold something PawMusic did not write ({found}). Studio will not run "
            "Git in this song until that is removed from .git/config in its folder.")


def _git(song_dir: Path, *args: str, check: bool = True) -> sp.CompletedProcess[str]:
    if args[0] != "init":
        check_song_git(song_dir)
    index_lock = Path(song_dir) / ".git" / "index.lock"
    # Under the song's lock no other PawMusic writer makes one, so one that appears is this Git's.
    lock_is_ours = _holds_song_lock(Path(song_dir)) and not os.path.lexists(index_lock)
    try:
        cp = run_child(
            ["git", "-C", str(song_dir), *GIT_OPTIONS, *GIT_DURABLE, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_git_env(),
            stdin=sp.DEVNULL,
            timeout=GIT_TIMEOUT_S,
        )
    except sp.TimeoutExpired:
        if lock_is_ours:  # run_child has ended Git, and its lock would stop every later command
            try:
                index_lock.unlink(missing_ok=True)
            except OSError:
                pass
        raise RuntimeError(f"git {' '.join(args)} timed out after {GIT_TIMEOUT_S:g}s") from None
    if check and cp.returncode != 0:
        msg = (cp.stderr or cp.stdout).strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {msg}")
    return cp


def ensure_outside_repo(song_dir: Path) -> Path:
    resolved = song_dir.resolve()
    if resolved == ROOT.resolve() or resolved.is_relative_to(ROOT.resolve()):
        raise ValueError(
            f"Song directory {resolved} must live outside the PawMusic repository {ROOT.resolve()}"
        )
    return resolved


def song_json_path(song_dir: Path) -> Path:
    return Path(song_dir) / "song.json"


def clip_source(track: dict[str, Any], clip: dict[str, Any]) -> str:
    """The recording a clip plays: its own, or the track's."""
    return clip.get("source") or track["source"]


def own_sources(track: dict[str, Any]) -> list[str]:
    """The recordings a track's clips name beside the track's own, each once, in the order they first appear."""
    clips = track.get("clips") if isinstance(track, dict) else None
    names = [c.get("source") for c in clips if isinstance(c, dict)] if isinstance(clips, list) else []
    return list(dict.fromkeys(name for name in names if isinstance(name, str) and name))


def lost_recording(root: Path, clip: dict[str, Any]) -> bool:
    """Whether the clip's own recording is not there. Only that clip goes unheard in Live."""
    return bool(clip.get("source")) and not resolve_song_asset(root, clip["source"]).is_file()


def song_recordings(song: dict[str, Any]) -> list[dict[str, Any]]:
    """Every file a song names and who names it: {"path", "track", "clip"}. "clip" is None for a
    track's own file; "track" is None for the master's reference."""
    found: list[dict[str, Any]] = []
    for tid, track in (song.get("tracks") or {}).items():
        if not isinstance(track, dict):
            continue
        if track.get("source"):
            found.append({"path": track["source"], "track": tid, "clip": None})
        for clip in track.get("clips") or []:
            if isinstance(clip, dict) and isinstance(clip.get("source"), str) and clip["source"]:
                found.append({"path": clip["source"], "track": tid, "clip": clip.get("id")})
    reference = ((song.get("master") or {}).get("reference") or {}) if isinstance(song.get("master"), dict) else {}
    if isinstance(reference, dict) and reference.get("path"):
        found.append({"path": reference["path"], "track": None, "clip": None})
    return found


def load_song(song_dir: Path) -> dict[str, Any]:
    root = Path(song_dir)
    path = song_json_path(root)
    _finish_interrupted(root)
    if not path.is_file():
        raise FileNotFoundError(f"Not a PawMusic song directory (missing {path})")
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    version = data.get("schema_version")
    if isinstance(version, int) and version > NEWER_SCHEMA_VERSION:
        raise ValueError(f"This song needs a newer version of PawMusic (song format {version}).")
    if version not in _FORMATS:
        raise ValueError(f"Unsupported song.json schema_version: {version}")
    _refuse_unknown_needs(data)
    sources = [str(track.get("source") or "") for track in (data.get("tracks") or {}).values()]
    safe_save.restore_under(root, [root / "midi", *(Path(os.path.realpath(root / s)).parent
                                                    for s in sources if s.lower().endswith((".mid", ".midi")))])
    _ensure_initial_journal(root)
    _warn_unknown(root, data)
    return plugin_paths.fill(root, data)


# A song names in "needs" what a reader has to know to play it right; this copy refuses any other name.
_KNOWN_NEEDS = frozenset({"clip-source"})
_NEED_NAMES = {"tempo-list": "tempo changes", "clip-source": "a recording per clip"}


def _refuse_unknown_needs(data: dict[str, Any]) -> None:
    needs = data.get("needs", [])
    if not isinstance(needs, list) or not all(isinstance(name, str) for name in needs):
        raise ValueError("Unsupported song.json needs: a list of names")
    unknown = [_NEED_NAMES.get(name, name) for name in needs if name not in _KNOWN_NEEDS]
    if unknown:
        raise ValueError(f"This song uses {' and '.join(unknown)}. Update PawMusic to open it.")


# What this copy reads. Anything else is kept when the song is saved, but not played, so it is said aloud.
_KNOWN_KEYS = {
    "song": {"schema_version", "needs", "name", "bpm", "time_signature", "key", "bars", "loop", "sections", "returns",
             "master", "tracks", "recovery", "sound"},
    "track": {"id", "kind", "source", "engine", "clips", "gain_db", "pan", "mute", "solo", "fx", "sends",
              "automation", "locked", "lock_sha256", "provenance", "timebase", "source_bpm", "warp_mode",
              "restored_from", "machines", plugin_print.KEY},
    "clip": {"id", "edit", "start_bar", "trim_start_s", "trim_end_s", "gain_db", "fade_in_s", "fade_out_s",
             "timebase", "print", "method", "heard", "sound", "source", "source_bpm", *_NEWER_CLIP_KEYS},
    "master": {"gain_db", "ceiling_db", "limiter", "tail_pad_s", "sidechain", "fx", "loudness_target_lufs",
               "true_peak_ceiling_dbtp", "normalize", "reference", "mix", "low_end", "automation", "machines", plugin_print.KEY},
    "loop": {"enabled", "start_bar", "end_bar", "tail_wrap_s", "past_end"},
}
_WARNED: set[tuple[str, str]] = set()


def unknown_content(data: dict[str, Any]) -> list[str]:
    """The parts of a song this version of PawMusic does not know, such as "tempo_map" or "track bass: groove"."""
    found: list[str] = []

    def check(kind: str, value: Any, where: str) -> None:
        if isinstance(value, dict):
            found.extend(f"{where}{key}" for key in value if key not in _KNOWN_KEYS[kind])

    check("song", data, "")
    check("master", data.get("master"), "master: ")
    check("loop", data.get("loop"), "loop: ")
    tracks = data.get("tracks")
    for tid, track in (tracks.items() if isinstance(tracks, dict) else ()):
        check("track", track, f"track {tid}: ")
        clips = track.get("clips") if isinstance(track, dict) else None
        for clip in clips if isinstance(clips, list) else ():
            check("clip", clip, f"a clip on {tid}: ")
    return list(dict.fromkeys(found))


def _unknown_text(found: list[str]) -> str:
    more = f" and {len(found) - 6} more" if len(found) > 6 else ""
    return (f"This song holds content this version of PawMusic does not know ({'; '.join(found[:6])}{more}). "
            "It is not played here, and may be lost if that part is changed. Update PawMusic to hear the song "
            "as it was made.")


def _warn_unknown(root: Path, data: dict[str, Any]) -> None:
    found = unknown_content(data)
    if not found:
        return
    key = (str(root.resolve()), "; ".join(found))
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"PawMusic ({root.name}): {_unknown_text(found)}", file=sys.stderr)


def song_notices(root: Path, data: dict[str, Any]) -> list[dict[str, str]]:
    """Everything the reader of this song should be told: unknown content and recent happenings."""
    found = unknown_content(data)
    rows = list(notices(root))
    if found:
        text = _unknown_text(found)
        rows.append({"id": "unknown-" + hashlib.sha256(text.encode()).hexdigest()[:12], "at": _now_iso(),
                     "kind": "unknown_content", "text": text})
    missing, changed = recordings.problems(root, data)
    for kind, files, said in (
            ("recording_missing", missing, "is missing from the song's recordings folder. Copy it back; a copy of "
             "the whole song folder holds it, a git clone does not."),
            ("recording_changed", changed, "was changed by another program. It is kept as it is now; versions "
             "saved before need the sound it had.")):
        if files:
            text = ", ".join(Path(rel).name for rel in files) + " " + said
            rows.append({"id": kind + "-" + hashlib.sha256(text.encode()).hexdigest()[:12], "at": _now_iso(),
                         "kind": kind, "text": text})
    read = set(_read_ids(root))
    return [row for row in rows if row["id"] not in read]


_FORMATS = tuple(range(SCHEMA_VERSION, NEWER_SCHEMA_VERSION + 1))


def _built_in_stages(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The built-in tools on every channel."""
    chains = [track.get("fx") for track in (data.get("tracks") or {}).values()]
    chains += [bus.get("chain") for bus in (data.get("returns") or {}).values() if isinstance(bus, dict)]
    chains.append((data.get("master") or {}).get("fx"))
    return [stage for chain in chains if isinstance(chain, list) for stage in chain
            if isinstance(stage, dict) and str(stage.get("fx") or "").startswith("paw:")]


def has_ceiling(data: dict[str, Any]) -> bool:
    """Whether the song has a true-peak ceiling of its own."""
    master = data.get("master") or {}
    return master.get("limiter") == "true_peak" and isinstance(master.get("ceiling_db"), (int, float))


def ceiling_in_core(data: dict[str, Any]) -> bool:
    """Whether the sound core's limiter plays the song's own ceiling at the end of a mix that runs outside
    the core: from sound revision 3, or when the song says what happens to low notes. `earlier` is the
    older limiter there. A mix in the core has the core's ceiling at every revision."""
    way = (data.get("master") or {}).get("low_end")
    return has_ceiling(data) and (way != "earlier" if way else sound_of(data) >= 3)


def _core_mix_ceiling(data: dict[str, Any]) -> bool:
    """Whether the core plays the ceiling of a song of an earlier revision too: its mix runs there with no
    built-in tool on the master to say so."""
    master = data.get("master") or {}
    return master.get("mix") == "core" and has_ceiling(data) and not master.get("fx")


def earlier_sound(data: dict[str, Any]) -> bool:
    """Whether a built-in tool or instrument, or the song's own ceiling, plays the sound of an earlier PawMusic.
    A track marked for itself was chosen that way and does not count."""
    instruments = [track.get("engine") or {} for track in (data.get("tracks") or {}).values() if track.get("kind") == "midi"]
    return (any(sound_of(data, stage) < SOUND_REVISION for stage in _built_in_stages(data))
            or any(has_versions(engine) and "sound" not in engine and not current_instrument(data, engine) for engine in instruments)
            or sound_of(data) < SOUND_REVISION and has_ceiling(data) and not (data.get("master") or {}).get("low_end"))


# Compressor movements an older copy does not have, by name and by their number in the control's list.
_NEWER_CHARACTERS = ("punch_steady", "punch_late", "warm_hold", "warm_glue", 3, 4, 5, 6)


def _newer_character(data: dict[str, Any]) -> bool:
    """Whether a compressor, one of a multiband's bands, or a lettered state kept beside them names such a movement."""
    holders = [*(data.get("tracks") or {}).values(), *(data.get("returns") or {}).values(), data.get("master") or {}]
    kept = [stage for holder in holders if isinstance(holder, dict)
            for slot in (holder.get("quick_states") or {}).values()
            for stages in (slot.get("kept") or {}).values() for stage in stages.values()]
    for stage in _built_in_stages(data) + kept:
        if stage.get("fx") in ("paw:comp", "paw:multiband"):
            params = stage.get("params") or {}
            if any(part.get("character") in _NEWER_CHARACTERS for part in (params, *(params.get("bands") or []))):
                return True
    return False


def _song_format(data: dict[str, Any]) -> int:
    """The format a song with this content is saved as, the highest its content needs.

    2: built-in tools on any channel, a mix that runs in the sound core, the string instruments, and clip
    or repair steps. 3: a chosen way of printing plug-ins, saved plug-in sounds kept in patches/,
    built-in tools, a clip's length and pitch or a track's instrument playing a sound revision after the
    first, a master that only turns the song down, a compressor movement added since, and a clip with a
    recording of its own (also named in "needs"). An older copy would not play these, or would play them
    the old way.
    """
    master = data.get("master") or {}
    tracks = list((data.get("tracks") or {}).values())
    built_in = _built_in_stages(data)
    newer = (
        master.get("mix") == "core"
        or any((track.get("engine") or {}).get("type") == "strings" for track in tracks)
        or bool(built_in)
        or any(clip.get(key) not in (None, "", [], {}) for track in tracks
               for clip in track.get("clips") or [] for key in _NEWER_CLIP_KEYS)
    )
    channels = plugin_print.channels(data).values()
    if (any(isinstance(c, dict) and plugin_print.KEY in c for c in channels) or any(True for _ in plugin_paths.holders(data))
            or any(sound_of(data, stage) != 1 for stage in built_in)
            or sound_of(data) != 1 and _core_mix_ceiling(data)
            or ceiling_in_core(data)
            or master.get("low_end") is not None
            or master.get("limiter") == "fixed_gain" or _newer_character(data)
            or any(clip.get("sound") for track in tracks for clip in track.get("clips") or [])
            or _song_needs(data)
            or any(current_instrument(data, track.get("engine")) for track in tracks if track.get("kind") == "midi")):
        return 3
    return 2 if newer else SCHEMA_VERSION


def _song_needs(data: dict[str, Any]) -> list[str]:
    """What a reader has to know to play this song, worked out from its content at each save."""
    return ["clip-source"] if any(own_sources(track) for track in (data.get("tracks") or {}).values()) else []


def _write_patches(root: Path, files: dict[str, bytes]) -> None:
    """The patch files a song is about to name are on the drive first. One that holds its bytes is left alone."""
    for name, data in files.items():
        path = resolve_song_asset(root, name)
        if path.is_file() and path.read_bytes() == data:
            continue
        _write_bytes(path, data)
    if files:
        _ignore_patches(root)


def _ignore_patches(root: Path) -> None:
    """Keep Git from refusing to switch versions over a patch file it does not track yet.

    Snapshots add the files they name themselves. The rule is local to this copy of the song, so it
    never shows up as a change to it.
    """
    info = root / ".git" / "info"
    if not (root / ".git").is_dir():
        return
    exclude = info / "exclude"
    text = exclude.read_text(encoding="utf-8", errors="replace") if exclude.is_file() else ""
    rule = f"/{plugin_paths.PATCHES}/"
    if rule not in text.splitlines():
        info.mkdir(exist_ok=True)
        _write_text_lf(exclude, text + ("" if not text or text.endswith("\n") else "\n") + rule + "\n")


def _prune_machines(data: dict[str, Any]) -> None:
    """`machines` beside a chain says which of its tools are one machine. A machine whose tools
    have all gone, however they were taken out, goes with them."""
    master = data.get("master") or {}
    holders = [(track, "fx") for track in (data.get("tracks") or {}).values()]
    holders += [(bus, "chain") for bus in (data.get("returns") or {}).values()]
    holders.append((master, "fx"))
    for holder, key in holders:
        if not isinstance(holder, dict) or "machines" not in holder:
            continue
        chain = holder.get(key) if isinstance(holder.get(key), list) else []
        ids = {stage.get("id") for stage in chain if isinstance(stage, dict)}
        kept = []
        for record in holder["machines"] if isinstance(holder["machines"], list) else []:
            if not isinstance(record, dict):
                continue
            tools = {part: tool if tool in ids else None for part, tool in (record.get("tools") or {}).items()}
            if any(tools.values()):
                kept.append({**record, "tools": tools})
        if kept:
            holder["machines"] = kept
        else:
            del holder["machines"]


def _flush_new_sources(root: Path, old: bytes | None, data: dict[str, Any]) -> None:
    """A recording or note file the song starts to name is on the drive before the song says so."""
    try:
        named = {name for t in json.loads(old)["tracks"].values() for name in (t.get("source"), *own_sources(t))} if old else set()
    except (ValueError, KeyError, TypeError, AttributeError):
        named = set()
    tracks = (data.get("tracks") or {}).values()
    for source in dict.fromkeys(name for track in tracks for name in (track.get("source"), *own_sources(track))):
        if source and source not in named:
            path = resolve_song_asset(root, source)
            if path.is_file():
                safe_save.flush(path)
                safe_save.sync_folder(path.parent)


@_song_write
def save_song(song_dir: Path, data: dict[str, Any]) -> None:
    root = Path(song_dir)
    path = song_json_path(root)
    new_bytes, patches = _song_bytes(data)
    old_bytes = path.read_bytes() if path.is_file() else None
    _write_patches(root, patches)
    if _EDIT_ROOT.get() == root.resolve():
        _flush_new_sources(root, old_bytes, data)
        _write_bytes(path, new_bytes)
        return
    _journal_ensure_current(root)
    if old_bytes == new_bytes:
        _write_bytes(path, new_bytes)
        return
    _flush_new_sources(root, old_bytes, data)
    saved = "not yet"

    def write() -> None:
        nonlocal saved
        saved = "started"
        _write_bytes(path, new_bytes)
        saved = "done"

    try:
        _journal_append(root, _capture_state(root, new_bytes), write=write)
    except Exception as exc:
        if saved == "started":
            raise  # the song itself could not be written
        if saved == "not yet":
            write()
        _history_missing(root, exc)


def resolve_song_asset(song_dir: Path, rel_path: str) -> Path:
    base = Path(song_dir).resolve()
    target = (base / rel_path).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Asset path escapes song directory: {rel_path}")
    return target


def bar_and_beat_seconds(bpm: float, time_signature) -> tuple[float, float]:
    """The length of a bar and of a quarter note. New code reads them here, so that one clock can replace them."""
    import midi_ops

    beat_s = 60.0 / float(bpm)
    return midi_ops.beats_per_bar((int(time_signature[0]), int(time_signature[1]))) * beat_s, beat_s


def sound_of(song: dict[str, Any], stage: dict[str, Any] | None = None) -> int:
    """The sound revision a stage of the song plays by, or without a stage the song itself
    (engine/CONTRACT.md, "Sound revisions")."""
    return (stage or {}).get("sound", song.get("sound", 1))


def default_song(name: str, bpm: float = 120.0, key: str = "C", bars: int = 8) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "sound": SOUND_REVISION,
        "name": name,
        "bpm": float(bpm),
        "time_signature": [4, 4],
        "key": key,
        "bars": int(bars),
        "loop": {
            "enabled": False,
            "start_bar": 0,
            "end_bar": None,
            "tail_wrap_s": 2.0,
            "past_end": "cut",
        },
        "sections": [],
        "returns": {
            "room": {"chain": "builtin:room", "gain_db": 0.0},
            "hall": {"chain": "builtin:hall", "gain_db": 0.0},
        },
        "master": {
            "gain_db": 0.0,
            "ceiling_db": -1.0,
            "limiter": "true_peak",
            "tail_pad_s": 2.0,
            "sidechain": None,
            "fx": [],
            "loudness_target_lufs": None,
            "true_peak_ceiling_dbtp": -1.0,
            "normalize": False,
            "reference": None,
        },
        "tracks": {},
    }


def init_song(
    song_dir: Path,
    name: str | None = None,
    bpm: float = 120.0,
    key: str = "C",
    bars: int = 8,
) -> dict[str, Any]:
    root = ensure_outside_repo(Path(song_dir))
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"Song initialization needs a new or empty directory: {root}")
    for sub in ("midi", "stems", "takes", "renders"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    _write_text_lf(root / ".gitignore", SONG_GITIGNORE)
    data = default_song(name or root.name, bpm=bpm, key=key, bars=bars)
    save_song(root, data)
    memory_text = (
        f"# {data['name']}\n\n"
        f"- Created: {_now_iso()}\n"
        f"- Tempo / Key / Bars: {data['bpm']} BPM, {data['key']}, {data['bars']} bars\n\n"
        "## Producer Log\n"
    )
    _write_text_lf(root / "memory.md", memory_text)
    if not (root / ".git").exists():
        cp = _git(root, "init", "-b", "main", check=False)
        if cp.returncode != 0:
            _git(root, "init")
            _git(root, "checkout", "-b", "main")
    snapshot(root, f"Initialize song {data['name']}")
    return data


def append_memory(song_dir: Path, note: str | None = None) -> str:
    root = Path(song_dir)
    mem = root / "memory.md"
    if note:
        with song_edit(root):  # two agents adding at once must both be kept
            existing = mem.read_text(encoding="utf-8") if mem.exists() else ""
            prefix = "" if (not existing or existing.endswith("\n")) else "\n"
            _write_text_lf(mem, f"{existing}{prefix}- [{_now_iso()}] {note.strip()}\n")
    return mem.read_text(encoding="utf-8") if mem.exists() else ""


def compute_track_lock_sha256(song_dir: Path, track: dict[str, Any], *, source: str | None = None,
                              renamed: dict[str, str] | None = None) -> str:
    """The lock's hash: the track as saved and the content of every recording it names. `source` and
    `renamed` say where the track's and its clips' recordings lie when they were moved."""
    src = resolve_song_asset(song_dir, source if source is not None else track["source"])
    if not src.is_file():
        raise FileNotFoundError(f"Cannot hash missing track source: {src}")
    # Over the saved sounds themselves, so that a lock made while they sat in song.json still holds.
    canonical_track = {k: v for k, v in plugin_paths.filled(song_dir, track).items() if k not in ("locked", "lock_sha256")}
    payload = {
        "track": canonical_track,
        "source_sha256": file_sha256(src),
    }
    own = {}
    for name in own_sources(track):
        path = resolve_song_asset(song_dir, (renamed or {}).get(name, name))
        if not path.is_file():
            raise FileNotFoundError(f"Cannot hash missing track source: {path}")
        own[name] = file_sha256(path)
    if own:
        payload["clip_sources"] = own
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def get_track(song: dict[str, Any], track_id: str) -> dict[str, Any]:
    tracks = song.get("tracks", {})
    if track_id not in tracks:
        raise KeyError(f"Unknown track '{track_id}'")
    return tracks[track_id]


def assert_unlocked(song_dir: Path, track_id: str) -> dict[str, Any]:
    song = load_song(song_dir)
    tracks = song.get("tracks", {})
    if track_id in tracks and tracks[track_id].get("locked"):
        raise PermissionError(
            f"Track '{track_id}' is locked ({tracks[track_id].get('lock_sha256', '')[:12]}); unlock it first."
        )
    return song


def verify_locks(song_dir: Path) -> list[str]:
    song = load_song(song_dir)
    verified: list[str] = []
    bad: list[str] = []
    for tid, track in song.get("tracks", {}).items():
        if not track.get("locked"):
            continue
        expected = track.get("lock_sha256")
        try:
            actual = compute_track_lock_sha256(song_dir, track)
        except FileNotFoundError:
            gone = [name for name in (track.get("source"), *own_sources(track)) if not resolve_song_asset(song_dir, name).is_file()]
            bad.append(f"{tid}: missing source {', '.join(gone) or track.get('source')}")
            continue
        if actual != expected:
            bad.append(f"{tid}: expected {str(expected)[:12]}, got {actual[:12]}")
        else:
            verified.append(tid)
    if bad:
        raise ValueError("Locked track integrity check failed: " + "; ".join(bad))
    return verified


def _check_track_timing(track: dict[str, Any], song_bpm: float) -> None:
    """Validate a track's timebase fields in place; beat-locking needs audio and a source tempo."""
    clips = track.get("clips")
    if clips is not None and (not isinstance(clips, list) or not all(isinstance(c, dict) for c in clips)):
        raise ValueError("clips must be a list of clip objects or null")
    base = track.get("timebase", "seconds")
    names = [base, *(c.get("timebase", base) for c in clips or [])]
    if any(name not in timing.TIMEBASES for name in names):
        raise ValueError(f"timebase must be one of {timing.TIMEBASES}")
    if track.get("warp_mode", timing.DEFAULT_WARP_MODE) not in timing.WARP_MODES:
        raise ValueError(f"warp_mode must be one of {timing.WARP_MODES}")
    if "source_bpm" in track:
        track["source_bpm"] = timing.check_bpm(track["source_bpm"], "source_bpm")
    for clip in clips or []:
        if "source_bpm" in clip:
            if "source" not in clip:
                raise ValueError("A clip holds its own source_bpm only beside its own recording (\"source\")")
            clip["source_bpm"] = timing.check_bpm(clip["source_bpm"], "A clip's source_bpm")
    if "beats" not in names:
        return
    audio = track["kind"] == "stem" or (track.get("engine") or {}).get("type") == "audio"
    if not audio:
        raise ValueError(f"Track '{track['id']}' is not audio; only audio clips can be beat-locked")
    # A take recorded in this session plays at the song tempo it was recorded at.
    track.setdefault("source_bpm", float(song_bpm))


PLUCK_TUNINGS = ("original", "tuned")

# The settings that pick a variant of an instrument's current version, with their values; the first is what a
# new track plays. Studio's table of names (miniapp/client/names.json) says what each is called and sounds like.
INSTRUMENT_CHOICES = {"tone": ("warm", "full", "clean"), "attack": ("touch", "alive", "steady"), "kit": ("touch", "classic", "big")}
# Which synths each of those belongs to.
CHOICE_SYNTHS = {"tone": ("saw", "square"), "attack": ("pluck",), "kit": ("kit",)}
STRING_CHOICES = {"high_notes": ("clear", "soft")}
# Instruments of PawMusic's plug-ins that have a current version of their own, the knobs their current version
# sets unless the track says otherwise, and the knobs that pick a variant. Copper's echo: 0 fixed times, 1
# dotted eighth and eighth, 2 quarter and dotted eighth of the song's tempo.
VERSIONED_PLUGINS = ("Axle", "Breaker", "Cedar", "Copper", "Lark", "Maple", "Pipit", "Walnut", "Willow")
PLUGIN_DEFAULTS = {"Copper": {"echo": 1}}
PLUGIN_CHOICES = {"Copper": {"echo": (0, 1, 2)}, "Maple": {"fade": (0, 1)}}


def has_versions(engine: dict[str, Any] | None) -> bool:
    engine = engine or {}
    if is_pluck(engine) and (engine.get("params") or {}).get("tuning") == "original":
        return False  # "original" asks for the pluck as it was made
    if engine.get("type") == "strings" and engine.get("name") == "modelled":
        return False
    kind = engine.get("type", "synth")
    return kind in ("synth", "strings") or (kind == "paw" and engine.get("name") in VERSIONED_PLUGINS)


def current_instrument(song: dict[str, Any], engine: dict[str, Any] | None) -> bool:
    """Whether a track's instrument plays its current version: by its own mark, else the song's."""
    return has_versions(engine) and sound_of(song, engine) >= INSTRUMENT_SOUND


def variant_settings(engine: dict[str, Any]) -> tuple[dict, dict]:
    """The settings that pick a variant of this instrument, with their values, and where the engine keeps
    them. A plug-in's knob that only shares a name is its own."""
    kind = engine.get("type", "synth")
    if kind == "synth":
        return INSTRUMENT_CHOICES, engine.get("params") or {}
    if kind == "strings":
        return STRING_CHOICES, engine.get("settings") or {}
    return PLUGIN_CHOICES.get(engine.get("name"), {}), engine.get("params") or {}


def _with_sound(kind: str, engine: dict[str, Any], previous: dict[str, Any] | None, song: dict[str, Any]) -> dict[str, Any]:
    """The instrument to store, marked where its current version has to be said.

    A track of an older song keeps the old version for as long as it keeps its instrument. One that gets
    another instrument, or is given a variant, plays the current one.
    """
    if kind != "midi" or not has_versions(engine):
        return engine
    settings, chosen = variant_settings(engine)
    for name, values in settings.items():
        if name in chosen and chosen[name] not in values:
            raise ValueError(f"'{name}' must be one of: {', '.join(map(str, values))}")
    if "sound" in engine:
        mark = engine["sound"]
        if not isinstance(mark, int) or isinstance(mark, bool) or not 1 <= mark <= SOUND_REVISION:
            raise ValueError(f"An instrument's sound is a whole number from 1 to {SOUND_REVISION}.")
        return engine
    old = (previous or {}).get("engine") or {}

    def which(spec):
        # A string starting point is an instrument of its own, and says which engine it is.
        kind = spec.get("type", "synth")
        return kind, spec.get("preset") or spec.get("name") if kind == "strings" else spec.get("name", "pluck")

    if previous and previous.get("kind") == "midi" and which(old) == which(engine):
        before = variant_settings(old)[1]
        if all(chosen[key] == before.get(key) for key in settings if key in chosen):
            return {**engine, "sound": old["sound"]} if "sound" in old else engine
    if song.get("sound", 1) < INSTRUMENT_SOUND:
        return {**engine, "sound": SOUND_REVISION}
    return engine


def pluck_is_tuned(params: dict[str, Any] | None) -> bool:
    """The one reading of the stored value: a pluck without it keeps the sound it was made with."""
    return (params or {}).get("tuning") == "tuned"


def is_pluck(engine: dict[str, Any] | None) -> bool:
    engine = engine or {}
    return engine.get("type", "synth") == "synth" and engine.get("name", "pluck") == "pluck"


def is_tuned_pluck(track: dict[str, Any]) -> bool:
    engine = track.get("engine")
    return track.get("kind") == "midi" and is_pluck(engine) and pluck_is_tuned((engine or {}).get("params"))


def _with_tuning(kind: str, engine: dict[str, Any], previous: dict[str, Any] | None) -> dict[str, Any]:
    """The instrument to store on a track.

    previous is the track being changed, replaced or copied. One that already
    played the pluck keeps its own tuning, stored or not. Any other track that
    becomes a pluck is new to it and stores the in-tune value.
    """
    if kind != "midi" or not is_pluck(engine):
        return engine
    params = dict(engine.get("params") or {})
    if "tuning" in params:
        if params["tuning"] not in PLUCK_TUNINGS:
            raise ValueError(f"Pluck tuning must be one of {PLUCK_TUNINGS}")
        return engine
    if previous and previous.get("kind") == "midi" and is_pluck(previous.get("engine")):
        kept = ((previous.get("engine") or {}).get("params") or {}).get("tuning")
        if kept is None:
            return engine
        params["tuning"] = kept
    else:
        params["tuning"] = "tuned"
    return {**engine, "params": params}


@_learns_plugins
@_song_write
def add_track(
    song_dir: Path,
    track_id: str,
    kind: str,
    source: str,
    engine: dict[str, Any] | None = None,
    gain_db: float = 0.0,
    pan: float = 0.0,
    sends: dict[str, float] | None = None,
    fx: list[dict[str, Any]] | None = None,
    clips: list[dict[str, Any]] | None = None,
    automation: dict[str, list[list[float]]] | None = None,
    provenance: dict[str, Any] | None = None,
    overwrite: bool = False,
    timebase: str | None = None,
    source_bpm: float | None = None,
    warp_mode: str | None = None,
    copy_of: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if kind not in TRACK_KINDS:
        raise ValueError(f"Invalid track kind '{kind}'; expected one of {TRACK_KINDS}")
    root = Path(song_dir)
    song = load_song(root)
    if any(t.casefold() == track_id.casefold() and t != track_id for t in song["tracks"]):
        raise FileExistsError(f"A track named '{track_id}' already exists with different casing")
    if track_id in song["tracks"]:
        if not overwrite:
            raise FileExistsError(f"Track '{track_id}' already exists")
        assert_unlocked(root, track_id)
    src_path = resolve_song_asset(root, source)
    if not src_path.is_file():
        raise FileNotFoundError(f"Track source does not exist: {src_path}")
    default_engine = (
        {"type": "synth", "name": "pluck", "preset": None, "params": {}}
        if kind == "midi"
        else {"type": "audio"}
    )
    before = copy_of or song["tracks"].get(track_id)
    chosen = _with_tuning(kind, engine_to_save(engine) if engine is not None else default_engine, before)
    track = {
        "id": track_id,
        "kind": kind,
        "source": src_path.relative_to(root.resolve()).as_posix(),
        "engine": _with_sound(kind, chosen, before, song),
        "clips": clips,
        "gain_db": float(gain_db),
        "pan": float(max(-1.0, min(1.0, pan))),
        "mute": False,
        "solo": False,
        "fx": fx or [],
        "sends": sends or {},
        "automation": automation or {},
        "locked": False,
        "lock_sha256": None,
        "provenance": provenance or {"origin": "human", "created_at": _now_iso()},
    }
    for key, value in (("timebase", timebase), ("source_bpm", source_bpm), ("warp_mode", warp_mode)):
        if value is not None:
            track[key] = value
    previous = copy_of or song["tracks"].get(track_id)
    plugin_print.mark(track, previous)
    plugin_print.pin(track, previous)
    check_clip_sources(root, track, track["clips"])
    _check_track_timing(track, song["bpm"])
    song["tracks"][track_id] = track
    save_song(root, song)
    warning = midi_tempo_warning(src_path, song) if kind == "midi" else None
    return {**track, "warnings": [warning]} if warning else track


def midi_tempo_warning(path: Path, song: dict[str, Any]) -> str | None:
    """The sentence for a track's MIDI file that changes tempo, with its bar in the song's meter."""
    import midi_ops

    try:
        doc = midi_ops.read_midi(path)
    except (OSError, EOFError, ValueError, KeyError, IndexError):
        return None
    signature = song.get("time_signature", [4, 4])
    return midi_ops.tempo_warning(doc, time_signature=(int(signature[0]), int(signature[1])))


_GENERATED = (".git", ".pawmusic", ".paw_cache", "renders")


def check_clip_sources(root: Path, track: dict[str, Any], clips: Any, held: list | None = None) -> None:
    """Validate, in place, the clips that name a recording of their own. `held` are the clips the track
    has: a recording one already names is left as written, so that a song with a missing file can still
    be edited."""
    audio = track["kind"] == "stem" or (track.get("engine") or {}).get("type") == "audio"
    known = {(c.get("id"), c.get("source")) for c in held or [] if isinstance(c, dict)}
    base = Path(root).resolve()
    for clip in clips if isinstance(clips, list) else ():
        if not isinstance(clip, dict) or "source" not in clip:
            continue
        if clip["source"] in (None, ""):
            del clip["source"]
            clip.pop("source_bpm", None)
            continue
        if (clip.get("id"), clip["source"]) in known:
            continue
        if not audio:
            raise ValueError(f"Track '{track['id']}' is not a recording; only clips on audio tracks name one.")
        if not isinstance(clip["source"], str):
            raise ValueError("A clip's source is the path of a recording in the song folder")
        path = resolve_song_asset(base, clip["source"])
        rel = path.relative_to(base)
        if rel.parts and rel.parts[0].casefold() in _GENERATED:
            raise ValueError(f"Copy generated audio to a source folder first: {clip['source']}")
        if not path.is_file():
            raise FileNotFoundError(f"Clip source does not exist: {path}")
        clip["source"] = rel.as_posix()
        if clip["source"] == track["source"]:
            del clip["source"]
            clip.pop("source_bpm", None)


@_learns_plugins
@_song_write
def update_track(song_dir: Path, track_id: str, **updates: Any) -> dict[str, Any]:
    root = Path(song_dir)
    song = assert_unlocked(root, track_id)
    track = get_track(song, track_id)
    before = dict(track)
    for k, v in updates.items():
        if v is None and k not in ("clips",):
            continue
        if k in ("locked", "lock_sha256", "id"):
            raise ValueError(f"Use dedicated lock/unlock operations instead of updating '{k}'")
        if k == "source":
            src_path = resolve_song_asset(root, str(v))
            if not src_path.is_file():
                raise FileNotFoundError(f"Track source does not exist: {src_path}")
            track["source"] = src_path.relative_to(root.resolve()).as_posix()
        elif k == "clips":
            track[k] = v
        elif k == "engine":
            track[k] = _with_sound(track["kind"], _with_tuning(track["kind"], engine_to_save(v), before), before, song)
        elif k == "pan":
            track["pan"] = float(max(-1.0, min(1.0, float(v))))
        elif k == "gain_db":
            track["gain_db"] = float(v)
        elif k == plugin_print.KEY:
            track[k] = plugin_print.check(v)
        else:
            track[k] = v
    if updates.get("engine") is not None or updates.get("fx") is not None:
        plugin_print.mark(track, before)
        plugin_print.pin(track, before)
    elif updates.get("automation") is not None:
        plugin_print.pin(track, before)
    if "clips" in updates:
        check_clip_sources(root, track, track["clips"], before.get("clips"))
    _check_track_timing(track, song["bpm"])
    save_song(root, song)
    return track


@_song_write
def set_tempo(song_dir: Path, bpm: float) -> dict[str, Any]:
    """Change the song tempo. MIDI and beat-locked audio follow; fixed-time audio does not.

    The change is one undo step. The result names every audio track that keeps
    its recorded speed and anything the new song end would cut off.
    """
    import daw

    root = Path(song_dir)
    new_bpm = timing.check_bpm(bpm)
    song = load_song(root)
    previous = float(song["bpm"])
    song["bpm"] = new_bpm
    beat_locked: list[str] = []
    fixed_time: list[str] = []
    for tid, track in song.get("tracks", {}).items():
        if track["kind"] != "stem" and (track.get("engine") or {}).get("type") != "audio":
            continue
        # A clip may override the track, which then only speaks for a track without clips.
        base = track.get("timebase", "seconds")
        bases = {c.get("timebase", base) for c in track.get("clips") or []} or {base}
        if "beats" in bases:
            beat_locked.append(tid)
        if "seconds" in bases:
            fixed_time.append(tid)
    warnings: list[str] = []
    if new_bpm != previous:
        for tid in fixed_time:
            warnings.append(f"Track '{tid}' keeps its recorded speed and will not follow the new tempo")
    if new_bpm != previous and not (song.get("loop") or {}).get("enabled"):
        ts = song.get("time_signature", [4, 4])
        bar_s = daw.midi_ops.beats_per_bar((int(ts[0]), int(ts[1]))) * 60.0 / new_bpm
        end_frame = daw._song_end_frame(song, bar_s)
        active = daw._sounding_tracks(song.get("tracks", {}))
        lost = daw._content_past_end(root, active, new_bpm, bar_s, end_frame, master=song.get("master"), returns=song.get("returns"))
        for tid, info in lost.items():
            if "notes_past_end" in info:
                warnings.append(f"Track '{tid}' would have {info['notes_past_end']} note(s) sounding past the song end")
            elif info.get("level_unknown") or info.get("adds_up") or info["peak_dbfs"] > daw.AUDIBLE_DBFS:
                warnings.append(f"Track '{tid}' would play {info['seconds_past_end']:.3f} s past the song end")
    save_song(root, song)
    return {"bpm": new_bpm, "previous_bpm": previous, "beat_locked": beat_locked,
            "fixed_time": fixed_time, "warnings": warnings}


@_song_write
def set_sections(song_dir: Path, sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    root = Path(song_dir)
    if not isinstance(sections, list):
        raise ValueError("sections must be a list of section objects")
    song = load_song(root)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in sections:
        if not isinstance(raw, dict):
            raise ValueError("Every section must be an object")
        sid = raw.get("id")
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError("Every section needs a non-empty string id")
        if sid in seen:
            raise ValueError(f"Duplicate section id '{sid}'")
        seen.add(sid)
        values: dict[str, Any] = {}
        for key in ("start_bar", "end_bar"):
            value = raw.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"Section '{sid}' needs a finite numeric {key}")
            values[key] = value
        start_bar = float(values["start_bar"])
        end_bar = float(values["end_bar"])
        if start_bar < 0.0:
            raise ValueError(f"Section '{sid}' starts before bar 0")
        if end_bar <= start_bar:
            raise ValueError(f"Section '{sid}' ends at or before its start (end_bar is exclusive)")
        name = raw.get("name", sid)
        if not isinstance(name, str):
            raise ValueError(f"Section '{sid}' name must be a string")
        color = raw.get("color", "#6b8cff")
        if color is not None and not isinstance(color, str):
            raise ValueError(f"Section '{sid}' color must be a string")
        out.append({"id": sid, "name": name, "start_bar": values["start_bar"], "end_bar": values["end_bar"], "color": color})
    out.sort(key=lambda item: (float(item["start_bar"]), float(item["end_bar"])))
    for prev, cur in zip(out, out[1:]):
        if float(cur["start_bar"]) < float(prev["end_bar"]):
            raise ValueError(f"Section '{cur['id']}' overlaps section '{prev['id']}'")
    song["sections"] = out
    save_song(root, song)
    return out


@_song_write
def record_state(song_dir: Path, label: str | None = None) -> dict[str, Any]:
    """Record the current on-disk state as an undo step (for writes made outside save_song)."""
    root = Path(song_dir)
    song = load_song(root)
    if _EDIT_ROOT.get() == root.resolve():
        return _state_response(root, "record", False)
    journal = _journal_ensure_current(root, history.actor(), str(label or ""))
    if label:
        states = journal.get("states") or []
        index = int(journal.get("index", -1))
        if 0 <= index < len(states) and not states[index].get("label"):
            states[index]["label"] = str(label)
            _journal_save(root, journal)
    return _state_response(root, "record", False) | {"song": song}


def _song_bytes(data: dict[str, Any]) -> tuple[bytes, dict[str, bytes]]:
    """song.json as PawMusic writes it, and the files of the plug-in sounds it names."""
    _prune_machines(data)
    if data.get("schema_version") in _FORMATS:
        needs = _song_needs(data)
        if needs:
            data["needs"] = needs
        else:
            data.pop("needs", None)
        data["schema_version"] = _song_format(data)
    stored, patches = plugin_paths.detached(data)
    return (json.dumps(stored, indent=2, sort_keys=False) + "\n").encode("utf-8"), patches


def _named_only(root: Path, song: dict[str, Any]) -> dict[str, Any]:
    """The song as the history reads it: a saved plug-in sound by its name, the sound itself in its file.
    A song an older PawMusic wrote may still hold it."""
    stored, patches = plugin_paths.detached(song)
    _write_patches(root, patches)
    return stored


def _built_in_places(key: tuple, value: Any) -> set[tuple]:
    """Where the built-in tools of one part of a song are: (channel…, tool, id)."""
    if not isinstance(value, dict):
        return set()
    if key[0] == "return":
        where, chain = key, value.get("chain")
    elif key[-1] == "fx":
        where, chain = key[:-1], value.get("chain")
    else:
        where, chain = key[:2], value.get("fx")
    return {(*where, stage.get("fx"), stage.get("id")) for stage in (chain if isinstance(chain, list) else [])
            if isinstance(stage, dict) and str(stage.get("fx") or "").startswith("paw:")}


def _keep_sound(root: Path, before: dict, after: dict, lines: list, step: dict) -> None:
    """Taking back a move to another sound changes how that step's tools and instruments play, not what was
    put on since: such a tool or instrument is marked with the sound it is heard with now."""
    heard = sound_of(before)
    if sound_of(after) == heard:
        return
    added: set[tuple] = set()
    chosen: dict[str, Any] = {}  # tracks whose instrument was chosen since, with what the move had left them
    for line in lines:
        if line["n"] <= step["n"] or line.get("kind") != "edit":
            continue
        for part in history.parts_of(root, line):
            key = part["key"]
            if key[0] == "master" and key[1] in ("ceiling_db", "limiter", "mix") and (_core_ceiling(before) or _core_ceiling(after)):
                raise history.Refused("The master ceiling was changed after the song moved to another sound, and "
                                      "taking that move back would change how it limits. Nothing was changed.")
            if key[0] in ("return", "master") or key[0] == "track" and key[2] in ("", "fx"):
                added |= _built_in_places(key, part["after"]) - _built_in_places(key, part["before"])
            if key[0] == "track" and key[2] in ("", "engine"):
                chosen.setdefault(key[1], part["before"] if key[2] else None)
    channels = [(("track", name), track, "fx") for name, track in (after.get("tracks") or {}).items()]
    channels += [(("return", name), bus, "chain") for name, bus in (after.get("returns") or {}).items()]
    channels.append((("master",), after.get("master") or {}, "fx"))
    for where, holder, key in channels:
        chain = holder.get(key) if isinstance(holder, dict) else None
        for stage in chain if isinstance(chain, list) else []:
            if isinstance(stage, dict) and (*where, stage.get("fx"), stage.get("id")) in added:
                stage.setdefault("sound", heard)
    for name, left in chosen.items():
        engine = ((after.get("tracks") or {}).get(name) or {}).get("engine")
        if engine and engine != left and has_versions(engine):
            engine.setdefault("sound", heard)


def _merged_notes(root: Path):
    def merge(key: tuple, base: str, mine: str, theirs: str) -> str:
        import midi_merge

        folder = root / HISTORY_DIR
        try:
            data = midi_merge.merge_files(_read_blob(root, base), _read_blob(root, mine), _read_blob(root, theirs), folder)
        except (midi_merge.Overlap, midi_merge.Timing):
            raise history.Conflict(key) from None
        return _store_blob(root, data)

    return merge


def _refuse_locked(before: dict[str, Any], after: dict[str, Any], changed: list) -> None:
    """A locked track keeps what it has: taking a step back may not change it unless it also unlocks it."""
    for name, track in (before.get("tracks") or {}).items():
        if not track.get("locked") or ("track", name, "lock") in changed:
            continue
        sources = {track.get("source"), *own_sources(track)}
        for key in changed:
            if (key[0] == "track" and key[1] == name) or (key[0] in ("file", "audio") and key[1] in sources):
                raise history.Conflict(("track", name, "lock"), "locked")


def _without_steps(root: Path, head: dict[str, Any], lines: list, targets: list, by: dict) -> tuple[bytes, dict]:
    """song.json and the files as they are with the target steps taken back, newest first. Nothing is
    written. Raises history.Conflict when that is not certain to leave others' work as it is."""
    raw = song_json_path(root).read_bytes()
    files = {("file", rel): hashlib.sha256(data).hexdigest() for rel, data in _midi_files(root, raw).items()}
    for target in targets:
        parts = history.parts_of(root, target)
        for part in parts:
            key = part["key"]
            if key[0] != "audio":
                continue
            path = resolve_song_asset(root, key[1])
            files.setdefault(key, file_sha256(path) if path.is_file() else history.MISSING)
            spec = (part.get("from_git") or {}).get(part["before"])
            if spec and not _intact(_blob_path(root, part["before"]), part["before"]):
                data = run_child(["git", "-C", str(root), "cat-file", "blob", spec], capture_output=True,
                                 env=_git_env(), stdin=sp.DEVNULL, timeout=GIT_TIMEOUT_S)
                if data.returncode or _store_blob(root, data.stdout) != part["before"]:
                    raise HistoryDamaged(f"The recording {Path(key[1]).name} of that version is gone")
        was, became = (target.get("song") or [None, None])
        # Nothing else happened since: the song from before comes back byte for byte.
        if (was is not None and became == hashlib.sha256(raw).hexdigest() and _intact(_blob_path(root, was), was)
                and all(files.get(part["key"], history.MISSING) == part["after"]
                        for part in parts if part["key"][0] in ("file", "audio"))):
            raw = _read_blob(root, was)
            for part in parts:
                if part["key"][0] in ("file", "audio"):
                    history.set_value({}, files, part["key"], part["before"])
            continue
        song, was_files = _named_only(root, json.loads(raw.decode("utf-8"))), dict(files)
        before_song = copy.deepcopy(song)
        try:
            history.take_back(song, files, parts, _merged_notes(root))
            _keep_sound(root, before_song, song, lines, target)
            changed = [part["key"] for part in history.diff(before_song, was_files, song, files)]
            _refuse_locked(before_song, song, changed)
            history.check(song, changed, lambda source: ("file", source) in files or (
                ("file", source) not in was_files and resolve_song_asset(root, source).is_file()))
        except history.Conflict as conflict:
            raise history.Refused(history.refusal(conflict, lines, target, song, by)) from None
        raw, patches = _song_bytes(song)
        _write_patches(root, patches)
    return raw, files


def _take_back(root: Path, kind: str, pick) -> dict[str, Any]:
    """Take steps back as one step of the writer's own: all of them, or nothing changes."""
    by = history.actor()
    journal = _journal_ensure_current(root)
    head = journal["states"][journal["index"]]
    lines = history.load(root)
    targets = pick(lines, by)
    action = "redo" if kind == "redo" else "undo"
    label = {"undo": "Undo of ", "redo": "Redo of ", "revert": "Took back "}[kind] + (
        targets[0]["label"].removeprefix("Undo of ") if len(targets) == 1 else f"{len(targets)} steps")
    try:
        raw, files = _without_steps(root, head, lines, targets, by)
        named = _named_midi(root, raw)
        stored = {key[1]: sha for key, sha in files.items() if key[0] == "file"}
        state = {"label": label, "created": _now_iso(), "song": _store_blob(root, raw),
                 "midi": {rel: sha for rel, sha in stored.items() if rel.startswith("midi/")}}
        elsewhere = {rel: sha for rel, sha in stored.items() if not rel.startswith("midi/") and rel in named}
        audio = {key[1]: sha for key, sha in files.items() if key[0] == "audio" and sha is not history.MISSING}
        if elsewhere:
            state["notes"] = elsewhere
        if audio:
            state["audio"] = audio
        staged = _staged_state(root, state)
    except (HistoryDamaged, history.Damaged) as exc:
        message = (f"{exc}. That step cannot be brought back, so it was taken out of the history and nothing "
                   f"was changed. {action.title()} again goes to the one after it.")
        history.append(root, [history.step(root, journal["steps"] + 1, "drop", by, "A damaged step", [],
                                           [target["n"] for target in targets],
                                           to=_state_digest(head))])
        _journal_save(root, {**journal, "steps": journal["steps"] + 1})
        _notice(root, "history_damaged", message)
        raise RuntimeError(message) from exc
    before = _with_files_of(root, head, state)
    # A restore leaves no recording in its own state, so what this step replaces is noted here for Redo.
    replaced = []
    for rel, sha in audio.items():
        path = resolve_song_asset(root, rel)
        now = file_sha256(path) if path.is_file() else history.MISSING
        if rel not in (head.get("audio") or {}) and now != sha:
            replaced.append({"key": ("audio", rel), "before": now, "after": sha})
    with _all_or_nothing(root, label, head, before) as change:
        _restore_state(root, state, staged)
        _journal_append(root, state, change, by=by, label=label, kind=kind,
                        targets=[target["n"] for target in targets], more=replaced)
    return _state_response(root, action, True) | {"step": journal["steps"] + 1, "label": targets[0]["label"],
                                                  "took_back": [target["n"] for target in targets]}


@_song_write
def undo(song_dir: Path) -> dict[str, Any]:
    """Take back the writer's own last change that still stands."""

    def pick(lines, by):
        mine = history.undoable(lines, by)
        if mine:
            return [mine[-1]]
        gone = history.cancelled(lines)
        other = next((line for line in reversed(lines) if line["kind"] in ("edit", "revert") and line["n"] not in gone), None)
        if other is None:
            raise RuntimeError("Nothing to undo")
        raise history.Refused(f"Nothing of your own to undo. The last change was made by {history.who(other['by'], by)}; "
                              "take it back in the Journal.")

    return _take_back(Path(song_dir), "undo", pick)


@_song_write
def redo(song_dir: Path) -> dict[str, Any]:
    def pick(lines, by):
        undone = history.redoable(lines, by)
        if not undone:
            raise RuntimeError("Nothing to redo")
        return [undone[-1]]

    return _take_back(Path(song_dir), "redo", pick)


@_song_write
def take_back(song_dir: Path, steps: list[int]) -> dict[str, Any]:
    """Take back chosen steps, whoever made them, as one step."""
    wanted = {int(n) for n in steps}
    if not wanted:
        raise ValueError("Name the step to take back")

    def pick(lines, by):
        gone = history.cancelled(lines)
        found = [line for line in reversed(lines) if line["n"] in wanted]
        if len(found) != len(wanted) or any(line["kind"] not in ("edit", "revert", "undo", "redo") for line in found):
            raise history.Refused("That step is not in this song's history. Nothing was changed.")
        standing = [line for line in found if line["n"] not in gone]
        if not standing:
            raise history.Refused("That change was already taken back. Nothing was changed.")
        return standing

    return _take_back(Path(song_dir), "revert", pick)


def steps_since(song_dir: Path, writer: str, since: str) -> list[int]:
    """The standing changes an agent made at or after an ISO time."""
    start = datetime.fromisoformat(str(since).replace("Z", "+00:00"))
    if start.tzinfo is None:
        start = start.astimezone()
    lines = history.load(Path(song_dir).resolve())
    gone = history.cancelled(lines)
    return [line["n"] for line in lines if line["kind"] in ("edit", "revert") and line["n"] not in gone
            and line["by"].get("kind") == "agent" and line["by"].get("name", "") == writer
            and datetime.fromisoformat(line["at"]) >= start]


def step_list(song_dir: Path, limit: int = 100) -> dict[str, Any]:
    """The newest steps, who made each, and whether it still stands."""
    root = Path(song_dir).resolve()
    lines = history.load(root)
    gone = history.cancelled(lines)
    by = history.actor()
    rows = [{"n": line["n"], "at": line["at"], "kind": line["kind"], "by": line["by"], "label": line["label"],
             "stands": line["n"] not in gone, **({"targets": line["targets"]} if line.get("targets") else {})}
            for line in lines if line["kind"] != "drop"]
    return {"steps": rows[-max(1, int(limit)):], "last": lines[-1]["n"] if lines else 0, **_position(root, by)}


@_song_write
def remove_track(song_dir: Path, track_id: str) -> dict[str, Any]:
    root = Path(song_dir)
    song = assert_unlocked(root, track_id)
    removed = song["tracks"].pop(track_id)
    save_song(root, song)
    return removed


@_song_write
def lock_track(song_dir: Path, track_id: str) -> str:
    root = Path(song_dir)
    song = load_song(root)
    track = get_track(song, track_id)
    digest = compute_track_lock_sha256(root, track)
    track["locked"] = True
    track["lock_sha256"] = digest
    save_song(root, song)
    reloaded = load_song(root)
    if reloaded["tracks"][track_id]["lock_sha256"] != digest:
        raise RuntimeError("Lock verification failed on read-back")
    return digest


@_song_write
def unlock_track(song_dir: Path, track_id: str) -> None:
    root = Path(song_dir)
    song = load_song(root)
    track = get_track(song, track_id)
    track["locked"] = False
    track["lock_sha256"] = None
    save_song(root, song)


# A song whose history Studio will not open still opens, plays and renders.
def current_branch(song_dir: Path) -> str:
    try:
        cp = _git(song_dir, "rev-parse", "--abbrev-ref", "HEAD", check=False)
    except UnsafeSongRepository:
        return "(unavailable)"
    return cp.stdout.strip() if cp.returncode == 0 else "(unborn)"


def current_commit(song_dir: Path) -> str:
    try:
        cp = _git(song_dir, "rev-parse", "--short", "HEAD", check=False)
    except UnsafeSongRepository:
        return "(none)"
    return cp.stdout.strip() if cp.returncode == 0 else "(none)"


def _tracked_song_paths(song_dir: Path) -> list[str]:
    paths = set()
    for name in (".gitignore", "song.json", "memory.md", recordings.LIST, "midi", "stems", "takes"):
        p = song_dir / name
        if p.exists():
            paths.add(name)
    song = load_song(song_dir)
    for row in song_recordings(song):
        source = row["path"]
        if row["track"] is None and Path(source).is_absolute() and not Path(source).resolve().is_relative_to(song_dir.resolve()):
            continue  # a reference outside the song folder
        rel = resolve_song_asset(song_dir, source).relative_to(song_dir.resolve())
        if rel.parts[0] in (".git", ".pawmusic", ".paw_cache", "renders"):
            raise ValueError(f"Copy generated audio to a source folder before snapshotting: {source}")
        if recordings.owns(rel.as_posix()):
            continue  # kept outside Git, listed by hash; one Git already holds is updated with the rest
        if rel.parts[0] not in paths:
            paths.add(rel.as_posix())
    return sorted(paths)


def _recordings_in_git(root: Path) -> frozenset[str]:
    """Files under recordings/ that Git already holds: they stay in Git."""
    listed = _git(root, "ls-files", "-z", "--", recordings.FOLDER).stdout
    return frozenset(filter(None, listed.split("\0")))


def _list_recordings(root: Path) -> None:
    """Write, beside song.json, the recordings the version being saved needs."""
    song = load_song(root)
    if recordings.named(root.resolve(), song):
        recordings.ignore(root)
    saved = _git(root, "cat-file", "blob", "HEAD:" + recordings.LIST, check=False)
    try:
        before = json.loads(saved.stdout) if saved.returncode == 0 else {}
    except ValueError:
        before = {}
    entries = recordings.listing(root, song, _recordings_in_git(root), before)
    if entries:
        _write_json(root / recordings.LIST, entries)
    elif saved.returncode == 0:
        (root / recordings.LIST).unlink(missing_ok=True)


def require_song_repo(root: Path) -> None:
    top = _git(root, "rev-parse", "--show-toplevel").stdout.strip()
    if not top or Path(top).resolve() != root.resolve():
        raise ValueError("This song needs its own Git repository.")


def _store_recordings(root: Path) -> None:
    """Compress new recordings into Git before the song's lock is taken, so edits go on meanwhile.

    A copy of the index is used: the real one, and what gets committed, are settled under the lock.
    """
    recordings.listing(root, load_song(root))  # new recordings are hashed here, not under the lock
    index = root / ".git" / "index"
    folders = [name for name in ("stems", "takes") if (root / name).is_dir()]
    if not folders:
        return
    (root / ".paw_cache").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root / ".paw_cache", prefix="index-") as tmp:
        env = dict(_git_env(), GIT_INDEX_FILE=str(Path(tmp) / "index"))
        if index.is_file():
            shutil.copy2(index, env["GIT_INDEX_FILE"])
        try:
            run_child(["git", "-C", str(root), *GIT_OPTIONS, *GIT_DURABLE, "add", "--", *folders],
                      capture_output=True, env=env, stdin=sp.DEVNULL, timeout=GIT_TIMEOUT_S)
        except sp.TimeoutExpired:
            pass  # the add under the lock reports what is wrong


def snapshot(song_dir: Path, message: str) -> str:
    root = Path(song_dir)
    require_song_repo(root)
    load_song(root)
    _store_recordings(root)
    with song_edit(root):  # song.json and the notes are read at one moment, between two edits
        _list_recordings(root)
        paths = _tracked_song_paths(root)
        if paths:
            _git(root, "--literal-pathspecs", "add", "--", *paths)
        patches = [name for name in plugin_paths.patch_names(load_song(root)) if (root / name).is_file()]
        if patches:
            _ignore_patches(root)
            _git(root, "--literal-pathspecs", "add", "--force", "--", *patches)
        _git(root, "add", "--update", "--", ".")
        diff = _git(root, "diff", "--cached", "--quiet", check=False)
        if diff.returncode == 0:
            return current_commit(root)
        _git(root, "-c", "gc.auto=0", "-c", "maintenance.auto=false", "commit", "-m", message)
        commit = current_commit(root)
    _git(root, "gc", "--auto", "--quiet", check=False)  # what the commit would have done, without the lock
    return commit


def branch(song_dir: Path, name: str, checkout_new: bool = True) -> str:
    root = Path(song_dir)
    require_song_repo(root)
    load_song(root)
    if checkout_new:
        _git(root, "checkout", "-b", name)
    else:
        _git(root, "branch", name)
    return current_branch(root)


def _require_clean(root: Path) -> None:
    require_song_repo(root)
    # Older song bundles only ignored WAVs one directory below renders/.
    paths = (".", ":(exclude)renders", ":(exclude).paw_cache", ":(exclude).pawmusic")
    changed = _git(root, "status", "--porcelain", "--untracked-files=no", "--", *paths).stdout
    # A recording an undone restore left behind is kept and blocks nothing: Git itself
    # refuses a switch that would write over it.
    added = _git(root, "ls-files", "--others", "--exclude-standard", "--", *paths,
                 ":(exclude)takes/restored", ":(exclude)recordings", ":(exclude)patches").stdout
    if changed.strip() or added.strip():
        raise RuntimeError(
            "Uncommitted song changes present; run 'snapshot' before switching branches."
        )


def _reset_history(root: Path) -> None:
    """Forget the history of a folder that was only just built."""
    state = _capture_state(root, song_json_path(root).read_bytes())
    (root / history.LOG).unlink(missing_ok=True)
    _journal_save(root, {"version": 1, "index": 0, "states": [state], "steps": 0})


def _recordings_between(root: Path, start: str, commit: str) -> dict[str, str]:
    """The recordings the song plays that a switch of versions rewrites, and their content now."""
    changed = set(_git(root, "diff", "--name-only", "-z", "--no-renames", start, commit).stdout.split("\0"))
    played = [name for track in load_song(root)["tracks"].values()
              for name in (*((track.get("source"),) if track.get("kind") == "stem" else ()), *own_sources(track))]
    return {name: file_sha256(resolve_song_asset(root, name)) for name in dict.fromkeys(played)
            if name in changed and resolve_song_asset(root, name).is_file()}


def _switch_back(root: Path, record: dict[str, Any]) -> None:
    """Undo a switch of versions that did not finish: Git's files first, then the song as it was."""
    switch = record["switch"]
    # Left by the Git that was stopped: the switch only starts when there is none.
    (root / ".git" / "index.lock").unlink(missing_ok=True)
    (root / ".git" / "HEAD.lock").unlink(missing_ok=True)
    _keep_replaced(root, record["before"])
    _git(root, "checkout", "-f", switch["from"])
    added = _git(root, "diff", "--name-only", "-z", "--no-renames", "--diff-filter=A", switch["from_commit"],
                 switch["to"]).stdout.split("\0")
    for rel in filter(None, added):
        path = resolve_song_asset(root, rel)
        if rel.startswith(plugin_paths.PATCHES + "/"):
            # Never removed. Taking the switch back may have, so it is written again.
            if not path.is_file():
                blob = run_child(["git", "-C", str(root), "cat-file", "blob", f"{switch['to']}:{rel}"],
                                 capture_output=True, env=_git_env(), stdin=sp.DEVNULL, timeout=GIT_TIMEOUT_S)
                if blob.returncode == 0:
                    _write_bytes(path, blob.stdout)
            continue
        if not path.is_file():
            continue
        wanted = _git(root, "rev-parse", "--verify", "--quiet", f"{switch['to']}:{rel}", check=False).stdout.strip()
        if _git(root, "hash-object", "--no-filters", "--", rel).stdout.strip() == wanted:
            path.unlink()  # written by the switch, not by the person
    _put_back(root, record["before"])


def _switch(root: Path, commit: str, label: str, *git_args: str) -> None:
    """Move the song to another version of itself so that all of its files move or none does."""
    for name in ("index.lock", "HEAD.lock"):
        if (root / ".git" / name).exists():
            raise RuntimeError(f"Git is busy with this song (.git/{name} exists); nothing was changed. "
                               "If no other program is using it, delete that file and try again.")
    journal = _journal_ensure_current(root)
    current = journal["states"][journal["index"]]
    head = _git(root, "symbolic-ref", "--quiet", "--short", "HEAD", check=False)
    start = _git(root, "rev-parse", "--verify", "HEAD").stdout.strip()
    switch = {"from": head.stdout.strip() if head.returncode == 0 else start, "from_commit": start, "to": commit}
    _ignore_patches(root)  # a version may track a patch file that is already here
    recordings = _recordings_between(root, start, commit)
    # A saved plug-in sound is never removed, but Git takes away one the other version does not track.
    gone = _git(root, "diff", "--name-only", "-z", "--no-renames", "--diff-filter=D", start, commit, "--",
                plugin_paths.PATCHES).stdout.split("\0")
    sounds = {rel: (root / rel).read_bytes() for rel in gone if rel and (root / rel).is_file()}
    with _all_or_nothing(root, label, current, take_back=lambda record: _switch_back(root, record),
                         switch=switch) as change:
        _git(root, "checkout", *git_args)
        _write_patches(root, sounds)
        state = _capture_state(root, song_json_path(root).read_bytes(), label)
        replaced = []
        for rel, sha in recordings.items():
            path = resolve_song_asset(root, rel)
            now = file_sha256(path) if path.is_file() else history.MISSING
            if now != sha:
                replaced.append({"key": ("audio", rel), "before": sha, "after": now,
                                 "from_git": {sha: f"{start}:{rel}"}})
        _journal_append(root, state, change, label=label, more=replaced, restart=True)


@_song_write
def checkout(song_dir: Path, ref: str) -> str:
    root = Path(song_dir)
    load_song(root)
    _require_clean(root)
    if not ref or ref.startswith("-"):
        raise ValueError("Invalid branch name")
    target = _git(root, "rev-parse", "--verify", "--quiet", "--end-of-options", ref + "^{commit}", check=False)
    commit = target.stdout.strip()
    if target.returncode == 0 and _git(root, "cat-file", "-e", commit + ":song.json", check=False).returncode:
        raise ValueError(f"{ref!r} holds no song.json and cannot be checked out. "
                         "A track snapshot restores its tracks instead.")
    if target.returncode:
        raise ValueError(f"Unknown branch or version {ref!r}")
    _switch(root, commit, f"Switch to {ref}", ref)
    return current_branch(root)


@_song_write
def restore_snapshot(song_dir: Path, ref: str) -> dict[str, Any]:
    root = Path(song_dir)
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("A snapshot ref is required")
    load_song(root)
    _require_clean(root)
    commit = _git(root, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").stdout.strip()
    _git(root, "cat-file", "-e", commit + ":song.json")
    branch_name = "version-" + commit[:8] + "-" + uuid4().hex[:6]
    _switch(root, commit, f"Restore version {commit[:8]}", "-b", branch_name, commit)
    return {"ref": ref, "branch": branch_name, "commit": current_commit(root), "head": current_branch(root)}


def list_branches(song_dir: Path) -> list[str]:
    cp = _git(Path(song_dir), "branch", "--list")
    return [line.strip() for line in cp.stdout.splitlines() if line.strip()]


def git_log(song_dir: Path, limit: int = 15) -> list[str]:
    cp = _git(Path(song_dir), "log", f"-n{int(limit)}", "--oneline")
    return [line.strip() for line in cp.stdout.splitlines() if line.strip()]


def status_summary(song_dir: Path) -> dict[str, Any]:
    root = Path(song_dir)
    song = load_song(root)
    lock_ok = True
    lock_err = None
    try:
        verified = verify_locks(root)
    except ValueError as exc:
        lock_ok = False
        lock_err = str(exc)
        verified = []
    return {
        "name": song["name"],
        "path": str(root.resolve()),
        "branch": current_branch(root),
        "commit": current_commit(root),
        "bpm": song["bpm"],
        "key": song["key"],
        "bars": song["bars"],
        "locks_ok": lock_ok,
        "locked_tracks": verified,
        "lock_error": lock_err,
        "notices": song_notices(root, song),
        "earlier_sound": earlier_sound(song),
        "tracks": {
            tid: {
                "kind": t["kind"],
                "source": t["source"],
                "engine": t["engine"],
                "gain_db": t["gain_db"],
                "pan": t["pan"],
                "mute": t["mute"],
                "solo": t["solo"],
                "locked": t["locked"],
            }
            for tid, t in song.get("tracks", {}).items()
        },
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PawMusic song state, Git versioning & track locks")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--name")
    p.add_argument("--bpm", type=float, default=120.0)
    p.add_argument("--key", default="C")
    p.add_argument("--bars", type=int, default=8)

    p = sub.add_parser("status")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("memory")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--append")

    p = sub.add_parser("add-track")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--id", required=True)
    p.add_argument("--kind", required=True, choices=TRACK_KINDS)
    p.add_argument("--source", required=True)
    p.add_argument("--engine-json")
    p.add_argument("--synth", default="pluck")
    p.add_argument("--paw")
    p.add_argument("--preset")
    p.add_argument("--sfz")
    p.add_argument("--strings", choices=("recorded", "modelled"), help="PawMusic's string instruments; see presets/strings")
    p.add_argument("--bank", help="sample bank of the recorded strings")
    p.add_argument("--vst3")
    p.add_argument("--gain-db", type=float, default=0.0)
    p.add_argument("--pan", type=float, default=0.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--timebase", choices=["seconds", "beats"],
                   help="beats: audio follows song tempo changes at its own pitch; seconds: keeps its recorded speed")
    p.add_argument("--source-bpm", type=float, help="Tempo the audio was recorded at (default: the song tempo)")
    p.add_argument("--warp-mode", choices=["stretch", "slices"])

    p = sub.add_parser("update-track")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--id", required=True)
    p.add_argument("--gain-db", type=float)
    p.add_argument("--pan", type=float)
    p.add_argument("--mute", choices=["true", "false"])
    p.add_argument("--solo", choices=["true", "false"])
    p.add_argument("--source")
    p.add_argument("--engine-json")
    p.add_argument("--timebase", choices=["seconds", "beats"],
                   help="beats: audio follows song tempo changes at its own pitch; seconds: keeps its recorded speed")
    p.add_argument("--source-bpm", type=float, help="Tempo the audio was recorded at (default: the song tempo)")
    p.add_argument("--warp-mode", choices=["stretch", "slices"])
    p.add_argument("--clips-json", help="Replace the clip list; a clip may set timebase to override the track")

    p = sub.add_parser("set-tempo")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--bpm", type=float, required=True)

    p = sub.add_parser("remove-track")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--id", required=True)

    for cmd_name in ("lock", "unlock"):
        p = sub.add_parser(cmd_name)
        p.add_argument("song_dir", type=Path)
        p.add_argument("track_id")

    p = sub.add_parser("verify-locks")
    p.add_argument("song_dir", type=Path)

    p = sub.add_parser("snapshot")
    p.add_argument("song_dir", type=Path)
    p.add_argument("-m", "--message", required=True)

    p = sub.add_parser("branch")
    p.add_argument("song_dir", type=Path)
    p.add_argument("name")
    p.add_argument("--no-checkout", action="store_true")

    p = sub.add_parser("checkout")
    p.add_argument("song_dir", type=Path)
    p.add_argument("ref")

    p = sub.add_parser("branches")
    p.add_argument("song_dir", type=Path)

    p = sub.add_parser("log")
    p.add_argument("song_dir", type=Path)
    p.add_argument("-n", "--limit", type=int, default=15)

    p = sub.add_parser("set-sections")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--json", required=True)

    for cmd_name in ("undo", "redo"):
        p = sub.add_parser(cmd_name)
        p.add_argument("song_dir", type=Path)

    p = sub.add_parser("restore-snapshot")
    p.add_argument("song_dir", type=Path)
    p.add_argument("ref")

    return ap


def _engine_from_args(args: argparse.Namespace) -> dict[str, Any] | None:
    if getattr(args, "engine_json", None):
        return json.loads(args.engine_json)
    if args.kind == "stem":
        return {"type": "audio"}
    if getattr(args, "paw", None):
        return {"type": "paw", "name": args.paw, "preset": args.preset, "params": {}}
    if getattr(args, "strings", None):
        engine = {"type": "strings", "name": args.strings, "preset": args.preset, "bank": args.bank, "path": args.sfz}
        return {k: v for k, v in engine.items() if v is not None}
    if getattr(args, "sfz", None):
        return {"type": "sfz", "path": args.sfz}
    if getattr(args, "vst3", None):
        return {"type": "vst3", "path": args.vst3, "params": {}}
    return {"type": "synth", "name": args.synth, "preset": None, "params": {}}


def _chosen_engine(song_dir: Path, track_id: str, engine: dict[str, Any] | None) -> dict[str, Any] | None:
    """The engine a command-line choice gives a track: the plug-in already there keeps its settings."""
    if engine is None or not song_json_path(Path(song_dir)).is_file():
        return engine
    try:
        song = load_song(Path(song_dir))
    except (OSError, ValueError, KeyError):
        return engine
    return plugin_paths.keep_vst3_settings(engine, ((song.get("tracks") or {}).get(track_id) or {}).get("engine"))


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "init":
        data = init_song(args.song_dir, name=args.name, bpm=args.bpm, key=args.key, bars=args.bars)
        print(json.dumps({"initialized": str(args.song_dir.resolve()), "name": data["name"]}))
    elif args.cmd == "status":
        st = status_summary(args.song_dir)
        if args.json:
            print(json.dumps(st, indent=2))
        else:
            print(f"{st['name']} [{st['branch']}@{st['commit']}] {st['bpm']} BPM {st['key']} ({st['bars']} bars) locks_ok={st['locks_ok']}")
            for row in st["notices"]:
                print(f"  ! {row['text']}")
            for tid, t in st["tracks"].items():
                flag = "LOCKED" if t["locked"] else "open"
                print(f"  - {tid}: {t['kind']} {t['source']} [{flag}] gain={t['gain_db']}dB pan={t['pan']}")
    elif args.cmd == "memory":
        print(append_memory(args.song_dir, args.append), end="")
    elif args.cmd == "add-track":
        t = add_track(
            args.song_dir,
            args.id,
            args.kind,
            args.source,
            engine=_chosen_engine(args.song_dir, args.id, _engine_from_args(args)) if args.overwrite else _engine_from_args(args),
            gain_db=args.gain_db,
            pan=args.pan,
            overwrite=args.overwrite,
            timebase=args.timebase,
            source_bpm=args.source_bpm,
            warp_mode=args.warp_mode,
        )
        print(json.dumps(t, indent=2))
    elif args.cmd == "update-track":
        kw: dict[str, Any] = {}
        if args.gain_db is not None:
            kw["gain_db"] = args.gain_db
        if args.pan is not None:
            kw["pan"] = args.pan
        if args.mute is not None:
            kw["mute"] = args.mute == "true"
        if args.solo is not None:
            kw["solo"] = args.solo == "true"
        if args.source is not None:
            kw["source"] = args.source
        if args.engine_json is not None:
            kw["engine"] = _chosen_engine(args.song_dir, args.id, json.loads(args.engine_json))
        for key in ("timebase", "source_bpm", "warp_mode"):
            if getattr(args, key) is not None:
                kw[key] = getattr(args, key)
        if args.clips_json is not None:
            kw["clips"] = json.loads(args.clips_json)
        t = update_track(args.song_dir, args.id, **kw)
        print(json.dumps(t, indent=2))
    elif args.cmd == "set-tempo":
        print(json.dumps(set_tempo(args.song_dir, args.bpm), indent=2))
    elif args.cmd == "remove-track":
        t = remove_track(args.song_dir, args.id)
        print(json.dumps({"removed": t["id"]}))
    elif args.cmd == "lock":
        digest = lock_track(args.song_dir, args.track_id)
        print(json.dumps({"locked": args.track_id, "sha256": digest}))
    elif args.cmd == "unlock":
        unlock_track(args.song_dir, args.track_id)
        print(json.dumps({"unlocked": args.track_id}))
    elif args.cmd == "verify-locks":
        verified = verify_locks(args.song_dir)
        print(json.dumps({"verified": verified}))
    elif args.cmd == "snapshot":
        import versions

        print(json.dumps(versions.save(args.song_dir, args.message)))
    elif args.cmd == "branch":
        b = branch(args.song_dir, args.name, checkout_new=not args.no_checkout)
        print(json.dumps({"branch": b}))
    elif args.cmd == "checkout":
        b = checkout(args.song_dir, args.ref)
        print(json.dumps({"branch": b}))
    elif args.cmd == "branches":
        print("\n".join(list_branches(args.song_dir)))
    elif args.cmd == "log":
        print("\n".join(git_log(args.song_dir, args.limit)))
    elif args.cmd == "set-sections":
        print(json.dumps(set_sections(args.song_dir, json.loads(args.json)), indent=2))
    elif args.cmd == "undo":
        print(json.dumps(undo(args.song_dir), indent=2))
    elif args.cmd == "redo":
        print(json.dumps(redo(args.song_dir), indent=2))
    elif args.cmd == "restore-snapshot":
        print(json.dumps(restore_snapshot(args.song_dir, args.ref), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
