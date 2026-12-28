"""Recordings kept once. New audio a song gets is a file in recordings/, named after what is in it,
never written again and not put into Git. Each saved version lists the recordings it needs by hash.
Recordings Git already holds stay where they are.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import safe_save

FOLDER = "recordings"
LIST = "recordings.json"
_SEEN = ".paw_cache/recordings.json"  # size, date and hash of each file, so only a new one is read
_HASHED = re.compile(r"-([0-9a-f]{8}|[0-9a-f]{16}|[0-9a-f]{64})$")
_SPARE = 16 * 1024 * 1024


def owns(rel: str) -> bool:
    parts = Path(str(rel).replace("\\", "/")).parts
    return len(parts) > 1 and parts[0].casefold() == FOLDER


def named(root: Path, song: dict) -> list[str]:
    """The recordings in recordings/ that the song plays, as paths in the song folder."""
    tracks = (song.get("tracks") or {}).values()
    found = [str(track.get("source") or "") for track in tracks]
    # A clip may play a recording of its own.
    found += [str(clip.get("source") or "") for track in tracks for clip in track.get("clips") or [] if isinstance(clip, dict)]
    found.append(str(((song.get("master") or {}).get("reference") or {}).get("path") or ""))
    rels = set()
    for source in found:
        path = Path(source)
        if path.is_absolute():  # an older song may name its own files in full
            if not path.resolve().is_relative_to(root):
                continue
            source = path.resolve().relative_to(root).as_posix()
        if owns(source):
            rels.add(source.replace("\\", "/"))
    return sorted(rels)


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seen(root: Path) -> dict:
    try:
        found = json.loads((root / _SEEN).read_bytes())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _remember(root: Path, rel: str, info: os.stat_result, sha: str) -> None:
    seen = {**_seen(root), rel: [info.st_size, info.st_mtime_ns, sha]}
    try:
        safe_save.replace(root / _SEEN, json.dumps(seen).encode("utf-8"))
    except OSError:
        pass  # it is only read again next time


def digest(root: Path, rel: str) -> str:
    """The file's hash, read again only when its size or date changed."""
    path = root / rel
    info = path.stat()
    row = _seen(root).get(rel)
    if isinstance(row, list) and row[:2] == [info.st_size, info.st_mtime_ns]:
        return row[2]
    sha = _hash(path)
    _remember(root, rel, info, sha)
    return sha


def ignore(root: Path) -> None:
    """Keep recordings/ out of Git in this copy of the song, whichever version's .gitignore is in place."""
    if not (root / ".git").is_dir():
        return
    path = root / ".git" / "info" / "exclude"
    try:
        text = path.read_bytes()
    except FileNotFoundError:
        text = b""
    rule = f"/{FOLDER}/".encode()
    if rule not in text.splitlines():
        safe_save.replace(path, text + (b"" if not text or text.endswith(b"\n") else b"\n") + rule + b"\n")


class _New:
    def __init__(self, path: Path):
        self.path = path  # write the audio here
        self.rel = ""  # where it is kept, once the block ends


@contextmanager
def new(root: Path, name: str, suffix: str = ".wav"):
    """Take in one new recording: write it to ``.path``; it is named for its content and published when the
    block ends. A block that fails, a full drive included, leaves nothing behind."""
    root = Path(root).resolve()
    folder = root / FOLDER
    if not folder.resolve().is_relative_to(root):
        raise ValueError("The recordings folder is a link out of the song.")
    safe_save.make_folders(folder)
    ignore(root)
    suffix = suffix.lower()
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")[:80] or "recording"
    made = _New(folder / f".new-{uuid4().hex}{suffix}")
    try:
        yield made
        sha = _hash(made.path)
        for width in (8, 16, 64):
            target = folder / f"{name}-{sha[:width]}{suffix}"
            if not os.path.lexists(target):
                safe_save.publish(made.path, target)
                break
            if target.is_file() and _hash(target) == sha:
                break  # already kept
        else:
            raise FileExistsError(f"{target.name} holds other audio; move it out of the recordings folder.")
        made.rel = f"{FOLDER}/{target.name}"
        _remember(root, made.rel, target.stat(), sha)
    finally:
        made.path.unlink(missing_ok=True)


def keep(root: Path, source: Path, name: str) -> str:
    """Copy an existing file into recordings/ and return where it is now."""
    with new(root, name, Path(source).suffix) as made:
        shutil.copyfile(source, made.path)
    return made.rel


def listing(root: Path, song: dict, tracked: frozenset[str] = frozenset(), before: dict | None = None) -> dict:
    """The list a version carries: {path: {sha256, bytes}}. A recording that is missing keeps what was
    known of it, so the version still says which file it needs."""
    root = Path(root).resolve()
    entries = {}
    for rel in named(root, song):
        if rel in tracked:
            continue
        path = root / rel
        if path.is_file():
            entries[rel] = {"sha256": digest(root, rel), "bytes": path.stat().st_size}
            continue
        row = _seen(root).get(rel)
        known = (before or {}).get(rel) or (isinstance(row, list) and {"sha256": row[2], "bytes": row[0]})
        if known:
            entries[rel] = known
    return entries


def problems(root: Path, song: dict) -> tuple[list[str], list[str]]:
    """The song's recordings that are missing, and those another program has changed."""
    root = Path(root).resolve()
    missing, changed = [], []
    for rel in named(root, song):
        path = root / rel
        if not path.is_file():
            missing.append(rel)
            continue
        claimed = _HASHED.search(path.stem)
        try:
            if claimed and not digest(root, rel).startswith(claimed.group(1)):
                changed.append(rel)
        except OSError:
            missing.append(rel)
    return missing, changed


def place(root: Path, dest: Path, wanted: dict[str, str | None]) -> None:
    """Give a private copy of the song its recordings: a second name for the file where the drive can,
    a copy where it cannot. Nothing may write into them there."""
    root, dest = Path(root).resolve(), Path(dest).resolve()
    for rel, sha in wanted.items():
        source = (root / rel).resolve()
        target = (dest / rel).resolve()
        if not owns(rel) or not source.is_relative_to(root) or not target.is_relative_to(dest):
            raise ValueError(f"Invalid recording path: {rel}")
        if not source.is_file():
            raise FileNotFoundError(f"Recording {source.name} is missing from this song's recordings folder. "
                                    "Copy it back and try again.")
        if sha and digest(root, rel) != sha:
            raise ValueError(f"Recording {source.name} was changed by another program since this version was "
                             "saved, so the version cannot be played as it was.")
        link(source, target)


def link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
        return
    except OSError:
        pass
    size = source.stat().st_size
    if shutil.disk_usage(target.parent).free < size + _SPARE:
        raise OSError(errno.ENOSPC, f"There is not enough free space to copy the recording {source.name}.")
    shutil.copyfile(source, target)
