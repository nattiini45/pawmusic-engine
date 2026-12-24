"""Git-versioned song project state, memory, and cryptographic track locks.

Songs always live outside the PawMusic checkout directory. Every song folder
holds ``song.json`` (canonical state), ``memory.md`` (producer notes),
``midi/``, ``stems/``, ``takes/``, ``renders/``, and its own Git repository.
"""

from __future__ import annotations

import argparse
import errno
import functools
import hashlib
import inspect
import json
import math
import os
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

import timing
from layout import ROOT
from plugin_paths import engine_to_save
from publication import NO_LOCKING

SCHEMA_VERSION = 1
SONG_GITIGNORE = """.paw_cache/
renders/
.pawmusic/
*.tmp
"""
TRACK_KINDS = ("midi", "stem")
HISTORY_DIR = ".paw_cache/undo"
HISTORY_LIMIT = 100
_EDIT_ROOT = ContextVar("song_edit", default=None)
SONG_LOCK = ".paw_cache/song.lock"
SONG_LOCK_TIMEOUT_S = 10.0


class SongBusyError(TimeoutError):
    """Another process kept the song's write lock for longer than an edit may wait."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write_text_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _write_json(path: Path, data: Any) -> None:
    _write_text_lf(path, json.dumps(data, indent=2, sort_keys=False) + "\n")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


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
        pause = min(pause * 2, 0.05)


@contextmanager
def song_edit(song_dir: Path):
    """Hold the song's write lock for one whole read-modify-write.

    Studio, connected agents, the CLI and jobs run in separate processes and each saves the
    song it read. Every writer of song.json, its MIDI and its undo history takes this lock, so
    an edit always starts from the last saved song and lands as its own undo step. Re-entering
    it in the same thread is free; the operating system releases it when the process ends.
    """
    root = Path(song_dir).resolve()
    deadline = time.monotonic() + SONG_LOCK_TIMEOUT_S
    with _HELD_GUARD:
        held = _HELD.setdefault(str(root), {"thread": threading.RLock(), "depth": 0, "fd": None})
    if not held["thread"].acquire(timeout=max(0.0, SONG_LOCK_TIMEOUT_S)):
        raise SongBusyError(f"Another edit in this process is still saving {root.name}; nothing was changed.")
    try:
        if held["depth"] == 0:
            held["fd"] = _lock_file(root, deadline)
        held["depth"] += 1
        try:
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
        if fn.__name__ != "save_song" and not path.is_file():
            raise FileNotFoundError(f"Not a PawMusic song directory (missing {path})")
        with song_edit(song_dir):
            return fn(*args, **kwargs)

    return locked


# ---- undo / redo journal -------------------------------------------------


def _journal_path(root: Path) -> Path:
    return root / HISTORY_DIR / "journal.json"


def _journal_load(root: Path) -> dict[str, Any] | None:
    path = _journal_path(root)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("states"), list):
        return None
    return data


def _journal_save(root: Path, journal: dict[str, Any]) -> None:
    _write_json(_journal_path(root), journal)


def _store_blob(root: Path, data: bytes) -> str:
    sha = hashlib.sha256(data).hexdigest()
    dest = root / HISTORY_DIR / "blobs" / sha
    if not dest.is_file():
        _write_bytes(dest, data)
    return sha


def _read_blob(root: Path, sha: str) -> bytes:
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("Invalid history hash")
    path = root / HISTORY_DIR / "blobs" / str(sha)
    if not path.is_file():
        raise RuntimeError(f"History blob missing: {sha}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise RuntimeError(f"History blob damaged: {sha}")
    return data


def _midi_files(root: Path) -> dict[str, bytes]:
    folder = root / "midi"
    out: dict[str, bytes] = {}
    if folder.is_dir():
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".mid", ".midi"):
                out[p.relative_to(root).as_posix()] = p.read_bytes()
    return out


def _capture_state(root: Path, song_bytes: bytes | None, label: str = "") -> dict[str, Any]:
    midi = _midi_files(root)
    return {
        "label": label or "",
        "created": _now_iso(),
        "song": _store_blob(root, song_bytes) if song_bytes is not None else None,
        "midi": {rel: _store_blob(root, data) for rel, data in midi.items()},
    }


def _state_equal(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    if not a or not b:
        return False
    return all(a.get(k, {}) == b.get(k, {}) for k in ("song", "midi", "audio"))


def _disk_state_matches(root: Path, state: dict[str, Any] | None) -> bool:
    path = song_json_path(root)
    song_bytes = path.read_bytes() if path.is_file() else None
    if state is None:
        return song_bytes is None and not _midi_files(root)
    song_sha = state.get("song")
    if song_sha is None:
        if song_bytes is not None:
            return False
    elif song_bytes is None or hashlib.sha256(song_bytes).hexdigest() != song_sha:
        return False
    midi = _midi_files(root)
    hashes = {rel: hashlib.sha256(data).hexdigest() for rel, data in midi.items()}
    for rel, sha in state.get("audio", {}).items():
        src = resolve_song_asset(root, rel)
        if not src.is_file() or file_sha256(src) != sha:
            return False
    return hashes == (state.get("midi") or {})


def _journal_ensure_current(root: Path) -> dict[str, Any]:
    """Make the journal's current entry match what is on disk, recording any unrecorded change."""
    journal = _journal_load(root)
    path = song_json_path(root)
    song_bytes = path.read_bytes() if path.is_file() else None
    if journal is None:
        states: list[dict[str, Any]] = []
        if song_bytes is not None:
            states.append(_capture_state(root, song_bytes))
        journal = {"version": 1, "index": len(states) - 1, "states": states}
        _journal_save(root, journal)
        return journal
    states = list(journal.get("states") or [])
    index = int(journal.get("index", len(states) - 1))
    if index < 0 or index >= len(states):
        index = len(states) - 1
    current = states[index] if index >= 0 else None
    if not _disk_state_matches(root, current):
        state = _capture_state(root, song_bytes)
        states = states[: index + 1] if index >= 0 else []
        if not (states and _state_equal(states[-1], state)):
            states.append(state)
        index = len(states) - 1
        journal = {"version": 1, "index": index, "states": states}
        _journal_save(root, journal)
    return {"version": 1, "index": index, "states": states}


def _journal_append(root: Path, state: dict[str, Any]) -> None:
    journal = _journal_load(root) or {"version": 1, "index": -1, "states": []}
    states = list(journal.get("states") or [])
    index = int(journal.get("index", len(states) - 1))
    states = states[: index + 1] if 0 <= index < len(states) else []
    if states and _state_equal(states[-1], state):
        return
    states.append(state)
    if len(states) > HISTORY_LIMIT:
        states = states[-HISTORY_LIMIT:]
    _journal_save(root, {"version": 1, "index": len(states) - 1, "states": states})


def _ensure_initial_journal(root: Path) -> None:
    if _journal_path(root).is_file():
        return
    try:
        with song_edit(root):
            if _journal_path(root).is_file():
                return
            state = _capture_state(root, song_json_path(root).read_bytes())
            _journal_save(root, {"version": 1, "index": 0, "states": [state]})
    except OSError as exc:
        # Read-only songs can still be auditioned. Surface the missing undo history.
        import warnings
        warnings.warn(f"Could not initialize song history: {exc}", RuntimeWarning, stacklevel=2)


def _restore_state(root: Path, state: dict[str, Any]) -> None:
    # Validate all inputs before changing a single file.
    target = state.get("midi") or {}
    staged = {}
    for rel, sha in target.items():
        if not isinstance(rel, str) or not rel.startswith("midi/") or ".." in Path(rel).parts:
            raise ValueError(f"Invalid journal path: {rel!r}")
        if Path(rel).suffix.lower() in (".mid", ".midi"):
            staged[resolve_song_asset(root, rel)] = _read_blob(root, sha)
    song_sha = state.get("song")
    if song_sha is not None:
        staged[song_json_path(root)] = _read_blob(root, song_sha)
        tracks = json.loads(staged[song_json_path(root)])["tracks"].values()
        stems = {t["source"] for t in tracks if t["kind"] == "stem"}
        for rel, sha in state.get("audio", {}).items():
            if rel not in stems:
                raise ValueError("Unexpected history audio source")
            staged[resolve_song_asset(root, rel)] = _read_blob(root, sha)
    for path, data in staged.items():
        _write_bytes(path, data)
    for rel in _midi_files(root).keys() - target.keys():
        resolve_song_asset(root, rel).unlink()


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
            yield
            after = _capture_state(root, song_json_path(root).read_bytes(), label)
            preserve(after)
            _journal_append(root, after)
        except Exception:
            _restore_state(root, before)
            raise
        finally:
            _EDIT_ROOT.reset(token)


def _state_response(root: Path, action: str, restored: bool, journal: dict[str, Any]) -> dict[str, Any]:
    states = journal.get("states") or []
    index = int(journal.get("index", -1))
    return {
        "action": action,
        "restored": restored,
        "index": index,
        "total": len(states),
        "can_undo": index > 0,
        "can_redo": index < len(states) - 1,
        "song": load_song(root),
    }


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


def _git(song_dir: Path, *args: str, check: bool = True) -> sp.CompletedProcess[str]:
    try:
        cp = run_child(
            ["git", "-C", str(song_dir), "-c", "core.autocrlf=false", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_git_env(),
            stdin=sp.DEVNULL,
            timeout=GIT_TIMEOUT_S,
        )
    except sp.TimeoutExpired:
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


def load_song(song_dir: Path) -> dict[str, Any]:
    root = Path(song_dir)
    path = song_json_path(root)
    if not path.is_file():
        raise FileNotFoundError(f"Not a PawMusic song directory (missing {path})")
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported song.json schema_version: {data.get('schema_version')}")
    _ensure_initial_journal(root)
    return data


@_song_write
def save_song(song_dir: Path, data: dict[str, Any]) -> None:
    root = Path(song_dir)
    path = song_json_path(root)
    if _EDIT_ROOT.get() == root.resolve():
        _write_json(path, data)
        return
    new_bytes = (json.dumps(data, indent=2, sort_keys=False) + "\n").encode("utf-8")
    old_bytes = path.read_bytes() if path.is_file() else None
    _journal_ensure_current(root)
    _write_json(path, data)
    if old_bytes != new_bytes:
        _journal_append(root, _capture_state(root, new_bytes))


def resolve_song_asset(song_dir: Path, rel_path: str) -> Path:
    base = Path(song_dir).resolve()
    target = (base / rel_path).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Asset path escapes song directory: {rel_path}")
    return target


def default_song(name: str, bpm: float = 120.0, key: str = "C", bars: int = 8) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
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
        existing = mem.read_text(encoding="utf-8") if mem.exists() else ""
        prefix = "" if (not existing or existing.endswith("\n")) else "\n"
        _write_text_lf(mem, f"{existing}{prefix}- [{_now_iso()}] {note.strip()}\n")
    return mem.read_text(encoding="utf-8") if mem.exists() else ""


def compute_track_lock_sha256(song_dir: Path, track: dict[str, Any], *, source: str | None = None) -> str:
    src = resolve_song_asset(song_dir, source if source is not None else track["source"])
    if not src.is_file():
        raise FileNotFoundError(f"Cannot hash missing track source: {src}")
    canonical_track = {k: v for k, v in track.items() if k not in ("locked", "lock_sha256")}
    payload = {
        "track": canonical_track,
        "source_sha256": file_sha256(src),
    }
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
            bad.append(f"{tid}: missing source {track.get('source')}")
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
    if "beats" not in names:
        return
    audio = track["kind"] == "stem" or (track.get("engine") or {}).get("type") == "audio"
    if not audio:
        raise ValueError(f"Track '{track['id']}' is not audio; only audio clips can be beat-locked")
    # A take recorded in this session plays at the song tempo it was recorded at.
    track.setdefault("source_bpm", float(song_bpm))


PLUCK_TUNINGS = ("original", "tuned")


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
    track = {
        "id": track_id,
        "kind": kind,
        "source": src_path.relative_to(root.resolve()).as_posix(),
        "engine": _with_tuning(kind, engine_to_save(engine) if engine is not None else default_engine,
                               copy_of or song["tracks"].get(track_id)),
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
    _check_track_timing(track, song["bpm"])
    song["tracks"][track_id] = track
    save_song(root, song)
    return track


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
        elif k == "engine":
            track[k] = _with_tuning(track["kind"], engine_to_save(v), before)
        elif k == "pan":
            track["pan"] = float(max(-1.0, min(1.0, float(v))))
        elif k == "gain_db":
            track["gain_db"] = float(v)
        else:
            track[k] = v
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
        lost = daw._content_past_end(root, active, new_bpm, bar_s, end_frame, master=song.get("master"))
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
        return _state_response(root, "record", False, _journal_load(root) or {})
    journal = _journal_ensure_current(root)
    if label:
        states = journal.get("states") or []
        index = int(journal.get("index", -1))
        if 0 <= index < len(states) and not states[index].get("label"):
            states[index]["label"] = str(label)
            _journal_save(root, journal)
    return _state_response(root, "record", False, journal) | {"song": song}


@_song_write
def undo(song_dir: Path) -> dict[str, Any]:
    root = Path(song_dir)
    journal = _journal_ensure_current(root)
    states = list(journal.get("states") or [])
    index = int(journal.get("index", -1))
    if index <= 0:
        raise RuntimeError("Nothing to undo")
    _restore_state(root, states[index - 1])
    journal["index"] = index - 1
    _journal_save(root, journal)
    return _state_response(root, "undo", True, journal)


@_song_write
def redo(song_dir: Path) -> dict[str, Any]:
    root = Path(song_dir)
    journal = _journal_ensure_current(root)
    states = list(journal.get("states") or [])
    index = int(journal.get("index", -1))
    if index >= len(states) - 1:
        raise RuntimeError("Nothing to redo")
    _restore_state(root, states[index + 1])
    journal["index"] = index + 1
    _journal_save(root, journal)
    return _state_response(root, "redo", True, journal)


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


def current_branch(song_dir: Path) -> str:
    cp = _git(song_dir, "rev-parse", "--abbrev-ref", "HEAD", check=False)
    return cp.stdout.strip() if cp.returncode == 0 else "(unborn)"


def current_commit(song_dir: Path) -> str:
    cp = _git(song_dir, "rev-parse", "--short", "HEAD", check=False)
    return cp.stdout.strip() if cp.returncode == 0 else "(none)"


def _tracked_song_paths(song_dir: Path) -> list[str]:
    paths = set()
    for name in (".gitignore", "song.json", "memory.md", "midi", "stems", "takes"):
        p = song_dir / name
        if p.exists():
            paths.add(name)
    song = load_song(song_dir)
    sources = [track["source"] for track in song["tracks"].values()]
    ref = (song.get("master") or {}).get("reference") or {}
    if ref.get("path"):
        reference = Path(ref["path"])
        if not reference.is_absolute() or reference.resolve().is_relative_to(song_dir.resolve()):
            sources.append(ref["path"])
    for source in sources:
        rel = resolve_song_asset(song_dir, source).relative_to(song_dir.resolve())
        if rel.parts[0] in (".git", ".pawmusic", ".paw_cache", "renders"):
            raise ValueError(f"Copy generated audio to a source folder before snapshotting: {source}")
        if rel.parts[0] not in paths:
            paths.add(rel.as_posix())
    return sorted(paths)


def require_song_repo(root: Path) -> None:
    top = _git(root, "rev-parse", "--show-toplevel").stdout.strip()
    if not top or Path(top).resolve() != root.resolve():
        raise ValueError("This song needs its own Git repository.")


def snapshot(song_dir: Path, message: str) -> str:
    root = Path(song_dir)
    require_song_repo(root)
    load_song(root)
    paths = _tracked_song_paths(root)
    if paths:
        _git(root, "--literal-pathspecs", "add", "--", *paths)
    _git(root, "add", "--update", "--", ".")
    diff = _git(root, "diff", "--cached", "--quiet", check=False)
    if diff.returncode == 0:
        return current_commit(root)
    _git(root, "commit", "-m", message)
    return current_commit(root)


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
                 ":(exclude)takes/restored").stdout
    if changed.strip() or added.strip():
        raise RuntimeError(
            "Uncommitted song changes present; run 'snapshot' before switching branches."
        )


def _reset_history(root: Path) -> None:
    state = _capture_state(root, song_json_path(root).read_bytes())
    _journal_save(root, {"version": 1, "index": 0, "states": [state]})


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
    _git(root, "checkout", ref)
    _reset_history(root)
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
    _git(root, "checkout", "-b", branch_name, commit)
    _reset_history(root)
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
    if getattr(args, "sfz", None):
        return {"type": "sfz", "path": args.sfz}
    if getattr(args, "vst3", None):
        return {"type": "vst3", "path": args.vst3, "params": {}}
    return {"type": "synth", "name": args.synth, "preset": None, "params": {}}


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
            engine=_engine_from_args(args),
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
            kw["engine"] = json.loads(args.engine_json)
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
