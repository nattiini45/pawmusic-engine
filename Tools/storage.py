"""Keeps a song folder small without losing anything.

A render folder is complete, packed or a recipe. Packed: its track files are stored once
each in renders/.store, in a lossless form that needs only NumPy and zlib, and come back
byte for byte. Recipe: the track files are gone and the song state they were made from is
kept in the song's Git repository; this happens only after a rebuild from that state
matched every byte. Nothing is deleted that this module cannot show PawMusic wrote.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import struct
import sys
import tempfile
import time
import zlib
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import plugin_paths
import project
import recordings

_log = logging.getLogger(__name__)

RECEIPT = "render_receipt.json"
PACKED = "packed.json"
STORE = "renders/.store"
SETTINGS = ".pawmusic/storage.json"
SEEN = ".pawmusic/seen"
USED = ".pawmusic/used"
KNOWN = ".pawmusic/storage-known.json"
SCRATCH = ".paw_cache/storage-work"
LOCK = ".paw_cache/storage.lock"
HOLD = ".paw_cache/storage.hold"
HOLD_S = 5.0
RECIPE_REFS = "refs/pawmusic/renders/"
MAGIC = b"PAWPACK1"
BLOCK = 1 << 18
RECENT_S = 30 * 60
PACKED_SHARE = 0.55
DEFAULT_LIMIT_GB = 8
TOTAL_GB = 20
# The most entries a Follow page holds at once. What they need is never removed.
FOLLOW_SHOWN = 800
GB = 1024 ** 3


class StorageBusy(RuntimeError):
    pass


class StalePlan(RuntimeError):
    pass


class Unrebuildable(RuntimeError):
    pass


# ---- files that may be touched ---------------------------------------------


def _is_link(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(os.path, "isjunction", lambda _p: False)(path))


def _inside(root: Path, path: Path) -> bool:
    """Whether path lies under root without a link anywhere on the way."""
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return False
    if ".." in parts:
        return False
    current = root
    for part in parts:
        current = current / part
        if _is_link(current):
            return False
    return True


def _file(root: Path, path: Path) -> bool:
    return _inside(root, path) and path.is_file()


def _hash(path: Path) -> str:
    return project.file_sha256(path)


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as out:
            json.dump(data, out, indent=1)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


# ---- locks ------------------------------------------------------------------


@contextmanager
def _file_lock(path: Path, wait_s: float, what: str):
    if _is_link(path):
        raise StorageBusy(what)
    deadline = time.monotonic() + wait_s
    handle = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        taken = project._try_lock(handle)
        while not taken and time.monotonic() < deadline:
            time.sleep(0.05)
            taken = project._try_lock(handle)
        if not taken:
            raise StorageBusy(what)
    except BaseException:
        os.close(handle)
        raise
    try:
        yield
    finally:
        project._unlock(handle)


@contextmanager
def _song_locked(root: Path, wait_s: float = 0.0):
    """One storage change per song at a time, over every process."""
    path = root / LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    with _file_lock(path, wait_s, "Another PawMusic is tidying or restoring this song. Try again shortly."):
        yield


@contextmanager
def _folder_locked(folder: Path):
    """The publisher's guard, so no render is installed while files here change."""
    with _file_lock(folder / ".publish.guard", 5.0, f"{folder.name} is being rendered."):
        if (folder / ".publishing").exists():
            raise StorageBusy(f"{folder.name} is being rendered.")
        yield


def _wait_while_held(root: Path) -> bool:
    """Studio touches the hold file while a song plays or renders; a cleanup waits for it to go stale."""
    mark = root / HOLD
    while True:
        try:
            held = time.time() - mark.stat().st_mtime < HOLD_S
        except OSError:
            held = False
        if not held:
            return False
        time.sleep(0.2)


def _last_seen(root: Path, tag: str) -> int:
    try:
        return (root / SEEN / tag).stat().st_mtime_ns
    except OSError:
        return 0


# ---- the lossless pack ------------------------------------------------------


def _layout(path: Path) -> dict | None:
    """Where the samples of a 32-bit float WAV lie, or None for anything else."""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            head = handle.read(12)
            if len(head) != 12 or head[:4] != b"RIFF" or head[8:] != b"WAVE":
                return None
            found: dict = {"peak_time": None}
            position = 12
            while position + 8 <= size:
                handle.seek(position)
                chunk, length = struct.unpack("<4sI", handle.read(8))
                if chunk == b"fmt " and length >= 16:
                    body = handle.read(min(length, 40))
                    tag, channels, rate, _byte_rate, _align, bits = struct.unpack("<HHIIHH", body[:16])
                    if tag == 0xFFFE and len(body) >= 26:
                        tag = struct.unpack("<H", body[24:26])[0]
                    if tag != 3 or bits != 32 or channels not in (1, 2):
                        return None
                    found.update(channels=channels, rate=rate)
                elif chunk == b"PEAK" and length >= 8:
                    found["peak_time"] = struct.unpack("<I", handle.read(8)[4:])[0]
                elif chunk == b"data":
                    if "channels" not in found or position + 8 + length > size or length % (4 * found["channels"]):
                        return None
                    found.update(offset=position + 8, length=length, frames=length // (4 * found["channels"]), size=size)
                    return found
                position += 8 + length + (length & 1)
    except (OSError, struct.error):
        return None
    return None


def _ordered(bits: np.ndarray) -> np.ndarray:
    return bits ^ np.where(bits >> 31, np.uint32(0xFFFFFFFF), np.uint32(0x80000000))


def _unordered(values: np.ndarray) -> np.ndarray:
    return values ^ np.where(values >> 31, np.uint32(0x80000000), np.uint32(0xFFFFFFFF))


def _encode_block(data: bytes, channels: int) -> bytes:
    values = _ordered(np.frombuffer(data, dtype="<u4").reshape(-1, channels))
    for _ in range(2):
        values = np.concatenate([values[:1], values[1:] - values[:-1]])
    if channels == 2:
        values[:, 1] -= values[:, 0]
    signed = values.view(np.int32)
    folded = ((signed << 1) ^ (signed >> 31)).view(np.uint32)
    planes = np.ascontiguousarray(folded.T).reshape(-1).view(np.uint8).reshape(-1, 4).T
    return zlib.compress(planes.tobytes(), 1)


def _decode_block(packed: bytes, channels: int) -> bytes:
    planes = np.frombuffer(zlib.decompress(packed), dtype=np.uint8).reshape(4, -1).T
    folded = np.ascontiguousarray(planes).view("<u4").reshape(channels, -1).T
    values = (folded >> 1) ^ (np.uint32(0) - (folded & 1))
    if channels == 2:
        values[:, 1] += values[:, 0]
    for _ in range(2):
        values = np.cumsum(values, axis=0, dtype=np.uint32)
    return _unordered(values).astype("<u4").tobytes()


def _write_pack(source: Path, layout: dict, sha: str, target: Path) -> None:
    channels = layout["channels"]
    with source.open("rb") as handle, target.open("wb") as out:
        head = handle.read(layout["offset"])
        handle.seek(layout["offset"] + layout["length"])
        tail = handle.read()
        header = json.dumps({"sha256": sha, "size": layout["size"], "channels": channels, "length": layout["length"],
                             "head": base64.b64encode(head).decode(), "tail": base64.b64encode(tail).decode()}).encode()
        out.write(MAGIC + struct.pack("<I", len(header)) + header)
        handle.seek(layout["offset"])
        left = layout["length"]
        while left:
            data = handle.read(min(left, BLOCK * 4 * channels))
            if not data:
                raise OSError(f"{source.name} became shorter while it was read")
            left -= len(data)
            block = _encode_block(data, channels)
            out.write(struct.pack("<I", len(block)) + block)
        out.flush()
        os.fsync(out.fileno())


def _unpack(pack: Path, target: Path | None) -> str:
    """Write the file a pack holds to target, or nowhere, and return its SHA-256."""
    digest = hashlib.sha256()
    try:
        with pack.open("rb") as handle, (target.open("wb") if target else open(os.devnull, "wb")) as out:
            if handle.read(len(MAGIC)) != MAGIC:
                raise ValueError("not a pack")
            header = json.loads(handle.read(struct.unpack("<I", handle.read(4))[0]))

            def write(data: bytes) -> None:
                digest.update(data)
                out.write(data)

            write(base64.b64decode(header["head"]))
            left = header["length"]
            while left:
                data = _decode_block(handle.read(struct.unpack("<I", handle.read(4))[0]), header["channels"])
                if not data:
                    raise ValueError("empty block")
                left -= len(data)
                write(data)
            write(base64.b64decode(header["tail"]))
    except (ValueError, KeyError, struct.error, zlib.error) as exc:
        raise OSError(f"The packed copy {pack.name} is damaged: {exc}") from exc
    return digest.hexdigest()


def _pack_path(root: Path, sha: str) -> Path:
    return root / STORE / f"{sha}.paw1"


def _store(root: Path, source: Path, layout: dict, sha: str, verified: set) -> Path:
    """Put one file in the store and read it back before anyone relies on it."""
    target = _pack_path(root, sha)
    if sha in verified:
        return target
    if not _inside(root, target.parent):
        raise OSError("The pack folder is a link; nothing was changed.")
    target.parent.mkdir(parents=True, exist_ok=True)
    if _file(root, target):
        try:
            if _unpack(target, None) == sha:
                verified.add(sha)
                return target
        except OSError as exc:
            _log.debug("A pack could not be read and is written again: %s", type(exc).__name__)
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=".", suffix=".tmp")
    os.close(handle)
    part = Path(name)
    try:
        _write_pack(source, layout, sha, part)
        if _unpack(part, None) != sha:
            raise OSError(f"{source.name} did not come back byte for byte; it stays as it is.")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    verified.add(sha)
    return target


# ---- renders ----------------------------------------------------------------


def _renders(root: Path):
    """Each render folder of the song with its receipt, without following a link."""
    base = root / "renders"
    if not _inside(root, base) or not base.is_dir():
        return
    for folder in sorted(base.iterdir()):
        if folder.name == ".store" or folder.name.startswith(".render-") or not _inside(root, folder) or not folder.is_dir():
            continue
        if _file(root, folder / RECEIPT):
            yield folder.name, folder, _read_json(folder / RECEIPT)


def _listed(receipt: dict) -> list[str]:
    """The track files the receipt says this render wrote."""
    names = [("stems", name) for name in receipt.get("track_stats") or {}]
    names += [("returns", name) for name in receipt.get("return_stats") or {}]
    safe = [f"{part}/{name}.wav" for part, name in names if name and not re.search(r'[\\/:]|^\.', name)]
    return safe + ["master.wav"]


def _full(receipt: dict) -> bool:
    return not (receipt.get("partial") or receipt.get("track_errors") or (receipt.get("range") or {}).get("trimmed"))


def _packed(folder: Path, receipt_sha: str | None = None) -> dict:
    """The packed files of a folder, if they belong to the render now in it."""
    data = _read_json(folder / PACKED) if not _is_link(folder / PACKED) else None
    receipt_sha = receipt_sha or (_hash(folder / RECEIPT) if (folder / RECEIPT).is_file() else None)
    if data and data.get("receipt_sha256") == receipt_sha and isinstance(data.get("files"), dict):
        return data
    return {"version": 1, "receipt_sha256": receipt_sha, "files": {}}


def entry(folder: Path, rel: str) -> dict | None:
    """What a render folder says about a track file that is not on disk."""
    return _packed(Path(folder))["files"].get(rel)


def _level(value: float) -> float:
    return round(float(20.0 * np.log10(max(value, 1e-12))), 2)


def _ours(path: Path, rel: str, receipt: dict) -> str | None:
    """The file's SHA-256 when PawMusic can show it wrote exactly this file, else None."""
    layout = _layout(path)
    if not layout:
        return None
    sha = _hash(path)
    listed = receipt.get("files")
    if isinstance(listed, dict):
        return sha if (listed.get(rel) or {}).get("sha256") == sha else None
    # Receipts from before the file hashes: only PawMusic's writer zeroes the time in the PEAK
    # chunk, and the levels written beside the render must be this file's.
    if layout["peak_time"] != 0 or layout["rate"] != 48000 or layout["channels"] != 2 or layout["frames"] != receipt.get("frames"):
        return None
    with path.open("rb") as handle:
        handle.seek(layout["offset"])
        audio = np.frombuffer(handle.read(layout["length"]), dtype="<f4")
    peak = _level(float(np.max(np.abs(audio))) if audio.size else 0.0)
    rms = _level(float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if audio.size else 0.0)
    part, _, name = rel.partition("/")
    if rel == "master.wav":
        said = (receipt.get("master_peak_dbfs"), receipt.get("master_rms_dbfs"))
    else:
        stats = (receipt.get("track_stats" if part == "stems" else "return_stats") or {}).get(name[:-4]) or {}
        said = (stats.get("peak_dbfs"), stats.get("rms_dbfs"))
    return sha if said == (peak, rms) else None


class _Known:
    """Remembers what each file was found to be, so a list does not read every file again."""

    def __init__(self, root: Path):
        self.root = root
        self.data = _read_json(root / KNOWN) or {}
        self.changed = False

    def of(self, path: Path, rel: str, receipt: dict, receipt_sha: str) -> str | None:
        info = path.stat()
        key = path.relative_to(self.root).as_posix()
        mark = [info.st_size, info.st_mtime_ns, receipt_sha]
        found = self.data.get(key)
        if found and found[:3] == mark:
            return found[3]
        sha = _ours(path, rel, receipt)
        self.data[key] = [*mark, sha]
        self.changed = True
        return sha

    def save(self) -> None:
        if self.changed:
            try:
                _write_json(self.root / KNOWN, self.data)
            except OSError as exc:
                _log.debug("The next list reads every file again: %s", type(exc).__name__)


# ---- what stays complete ----------------------------------------------------


def settings(root: Path) -> dict:
    data = _read_json(Path(root) / SETTINGS) or {}
    return {"auto": data.get("auto"), "limit_gb": data.get("limit_gb"), "keep": list(data.get("keep") or []),
            "held": dict(data.get("held") or {})}


def _save_settings(root: Path, **change) -> dict:
    with project.song_edit(root):
        data = settings(root)
        data.update(change)
        _write_json(root / SETTINGS, data)
    return data


def keep(root: Path, tag: str, on: bool = True) -> list[str]:
    root = Path(root).resolve()
    names = [name for name in settings(root)["keep"] if name != tag]
    if on:
        if not any(name == tag for name, _folder, _receipt in _renders(root)):
            raise ValueError(f"There is no render called {tag}.")
        names.append(tag)
    return _save_settings(root, keep=names)["keep"]


def limit_off(root: Path) -> dict:
    return _save_settings(Path(root).resolve(), limit_gb=None)


def hold(root: Path, tag: str, why: str) -> None:
    """Keep a render complete because something outside the song reads its files."""
    root = Path(root).resolve()
    _save_settings(root, held={**settings(root)["held"], tag: why})


def seen(root: Path, tag: str) -> None:
    """Note that a render was just read or written; it stays complete for a while."""
    mark = Path(root) / SEEN / tag
    try:
        if _inside(Path(root), mark):
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.touch()
    except OSError as exc:
        _log.debug("A render could not be marked as in use: %s", type(exc).__name__)


def _protected(root: Path, renders: list) -> dict[str, str]:
    chosen = settings(root)
    full = [(folder.joinpath(RECEIPT).stat().st_mtime_ns, tag) for tag, folder, receipt in renders if receipt and _full(receipt)]
    newest = max(full)[1] if full else None
    now = time.time()
    why = {}
    for tag, folder, receipt in renders:
        used = max((path.stat().st_mtime for path in (folder / RECEIPT, root / SEEN / tag) if path.is_file()), default=0)
        if receipt is None:
            why[tag] = "its receipt cannot be read"
        elif (folder / ".publishing").exists():
            why[tag] = "being rendered"
        elif tag in chosen["keep"]:
            why[tag] = "marked Keep"
        elif tag == newest:
            why[tag] = "the newest render"
        elif tag == "studio" and _full(receipt):
            why[tag] = "the Studio mix"
        elif (folder / "master.ai.wav").exists():
            why[tag] = "has an AI master"
        elif tag in chosen["held"]:
            why[tag] = chosen["held"][tag]
        elif now - used < RECENT_S:
            why[tag] = "used in the last half hour"
    return why


# ---- listing ----------------------------------------------------------------


def _walk(folder: Path):
    """Every file below folder with its lstat, never through a link."""
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return
    for item in entries:
        path = Path(item.path)
        if _is_link(path):
            continue
        if item.is_dir(follow_symlinks=False):
            yield from _walk(path)
        else:
            try:
                yield path, os.lstat(path)
            except OSError:
                continue


_PARTS = ((("renders",), "renders"), ((".paw_cache", "undo"), "undo"), ((".pawmusic", "history"), "undo"), ((".paw_cache", "range_takes"), "take proposals"),
          ((".paw_cache",), "track cache"), ((".pawmusic", "follow"), "Follow"), ((".pawmusic", "objects"), "version mixes"),
          (("recordings",), "recordings"), (("stems",), "recordings"), (("takes",), "recordings"), ((".git",), "history"))


def usage(root: Path) -> dict:
    """How much disk a song uses, counting a file that is linked twice once."""
    root = Path(root).resolve()
    counted: set = set()
    parts: dict[str, int] = {}
    total = 0
    for path, info in _walk(root):
        if info.st_ino and (info.st_dev, info.st_ino) in counted:
            continue
        counted.add((info.st_dev, info.st_ino))
        rel = path.relative_to(root).parts
        name = next((label for prefix, label in _PARTS if rel[: len(prefix)] == prefix), "other")
        parts[name] = parts.get(name, 0) + info.st_size
        total += info.st_size
    renders = list(_renders(root))
    protected = _protected(root, renders)
    rows = []
    for tag, folder, receipt in renders:
        packed = _packed(folder)["files"]
        gone = [rel for rel in packed if not (folder / rel).is_file()]
        state = "recipe" if any(packed[rel].get("dropped") for rel in gone) else "packed" if gone else "complete"
        rows.append({"tag": tag, "state": state, "bytes": sum(info.st_size for _path, info in _walk(folder)),
                     "made": (folder / RECEIPT).stat().st_mtime, "why_complete": protected.get(tag),
                     "keep": tag in settings(root)["keep"]})
    rows.sort(key=lambda row: row["made"], reverse=True)
    return {"total": total, "parts": parts, "renders": rows, "settings": settings(root)}


def _referenced_packs(root: Path) -> set[str] | None:
    """Every pack a render folder names, or None when one of them cannot be read."""
    found = set()
    base = root / "renders"
    for path, _info in _walk(base):
        if path.name != PACKED:
            continue
        data = _read_json(path)
        if data is None:
            return None
        found.update(item.get("pack") for item in data.get("files", {}).values() if item.get("pack"))
    return found


def _unused_packs(root: Path) -> list[Path]:
    referenced = _referenced_packs(root)
    store = root / STORE
    if referenced is None or not _inside(root, store) or not store.is_dir():
        return []
    return [path for path in sorted(store.iterdir())
            if _file(root, path) and re.fullmatch(r"[0-9a-f]{64}\.paw1", path.name) and path.stem not in referenced]


def _uses_outside_instruments(song: dict) -> bool:
    return any((track.get("engine") or {}).get("type") in ("vst3", "sfz") for track in (song.get("tracks") or {}).values())


def _unused_mixes(root: Path) -> list[Path]:
    """Version mixes no current record names; Compare makes them again when asked."""
    store = root / ".pawmusic" / "objects"
    if not _inside(root, store) or not store.is_dir():
        return []
    try:
        if _uses_outside_instruments(project.load_song(root)):
            return []
        import versions

        engine = versions._engine()
    except (OSError, ValueError, KeyError, ImportError):
        return []
    named = {(_read_json(path) or {}).get("audio") for path in (root / ".pawmusic" / "versions").glob(f"*-{engine}.json")}
    old = time.time() - 3600
    return [path for path in sorted(store.glob("*.wav"))
            if _file(root, path) and path.stem not in named and re.fullmatch(r"[0-9a-f]{64}", path.stem)
            and path.stat().st_mtime < old and _hash(path) == path.stem]


def _stale_cache(root: Path, renders: list, protected: dict) -> list[Path]:
    """Track cache files no render that stays complete uses."""
    cache = root / ".paw_cache"
    if not _inside(root, cache) or not cache.is_dir():
        return []
    import daw

    needed = set()
    for tag, _folder, receipt in renders:
        if tag in protected and receipt:
            needed.update((receipt.get("raw_files") or {}).values())
            needed.update((receipt.get("raw_returns") or {}).values())
    try:
        song = project.load_song(root)
    except (OSError, ValueError, KeyError):
        return []
    sources = tuple(root / str(name) for track in song["tracks"].values() for name in (track.get("source", ""), *project.own_sources(track)))
    names = daw._prune_track_cache(cache, needed, max_bytes=0, sources=sources, dry_run=True)
    # A second name, such as Follow's copy, keeps the bytes: removing this one would make no room.
    return [cache / name for name in names if (cache / name).stat().st_nlink == 1]


def _old_checks(root: Path) -> list[Path]:
    """Note checks and the clips to hear them by; checking the notes again makes them again."""
    import daw

    folder = root / ".paw_cache" / "notecheck"
    if not _inside(root, folder) or not folder.is_dir():
        return []
    old = time.time() - daw.CACHE_COLD_S
    return [path for path in sorted(folder.iterdir())
            if re.fullmatch(r"[0-9a-f]{16}\.json|hear_[0-9a-f]{24}\.wav", path.name) and _file(root, path)
            and path.stat().st_nlink == 1 and path.stat().st_mtime < old]


def _state_names(path: Path) -> set[str] | None:
    """The kept copies a Follow state names, or None when it cannot be read."""
    data = _read_json(path)
    if data is None:
        return None
    named = [data.get("song"), *(data.get("midi") or {}).values(), *(data.get("audio") or {}).values()]
    return {name for name in named if isinstance(name, str)}


def _unused(path: Path, root: Path) -> bool:
    """A Follow file nobody has written or dated for an hour, and that no second name keeps."""
    if not _file(root, path):
        return False
    info = path.stat()
    return info.st_nlink == 1 and info.st_mtime < time.time() - 3600


def _old_follow(root: Path) -> list[list[Path]]:
    """What Follow keeps only for changes older than a page can show, in the order it may go: copies no
    state names, then each old state, oldest first, with the copies no later one needs. The written history
    stays, and nothing is named when it cannot be told what the shown entries need."""
    base = root / ".pawmusic" / "follow"
    states, blobs = base / "states", base / "blobs"
    if not (_inside(root, states) and _inside(root, blobs) and states.is_dir() and blobs.is_dir()):
        return []
    shown: set = set()
    try:
        history, meta = base / "history.jsonl", base / "meta.json"
        if history.exists():
            with history.open(encoding="utf-8", errors="replace") as lines:
                for line in deque((line for line in lines if line.strip()), FOLLOW_SHOWN):
                    shown.update(re.findall(r'"([0-9a-f]{32})"', line))
        if meta.exists():
            shown.add(json.loads(meta.read_text(encoding="utf-8")).get("state"))
    except (OSError, ValueError, AttributeError):
        return []
    kept, old = set(), []
    for path in states.glob("*.json"):
        if not re.fullmatch(r"[0-9a-f]{32}", path.stem) or not _file(root, path):
            continue
        named = _state_names(path)
        if path.stem in shown or not _unused(path, root):
            if named is None:
                return []
            kept |= named
        else:
            old.append((path.stat().st_mtime, path.name, path, named or set()))
    held = Counter(name for *_, named in old for name in named - kept)
    copies = {path.name: path for path in blobs.iterdir() if re.fullmatch(r"[0-9a-f]{64}|.+\.tmp", path.name)}
    loose = [path for name, path in sorted(copies.items()) if name not in kept and name not in held and _unused(path, root)]
    groups = [loose] if loose else []
    for *_, path, named in sorted(old):
        files = [path]
        for name in named - kept:
            held[name] -= 1
            if not held[name] and name in copies and _unused(copies[name], root):
                files.append(copies[name])
        groups.append(files)
    return groups


def _size(paths) -> int:
    return sum(path.stat().st_size for path in paths)


def _action(kind: str, root: Path, paths: list[Path], frees: int, **more) -> dict:
    marks = [[path.relative_to(root).as_posix(), path.stat().st_size, path.stat().st_mtime_ns] for path in paths]
    return {"kind": kind, **more, "files": [mark[0] for mark in marks], "bytes": sum(mark[1] for mark in marks),
            "frees": max(0, frees), "marks": marks}


def default_limit_gb(root: Path) -> int:
    """Room for what has to stay complete, with some to spare."""
    used = usage(root)
    fixed = used["total"] - sum(row["bytes"] for row in used["renders"] if not row["why_complete"])
    return max(DEFAULT_LIMIT_GB, int(fixed / GB) + 3)


def plan(root: Path, *, drop: bool = False, limit_gb: float | None = None) -> dict:
    """What a cleanup would change. Changes nothing but its own memory of file hashes."""
    root = Path(root).resolve()
    project.load_song(root)
    if limit_gb is not None and not (limit_gb > 0 and limit_gb < 1e6):
        raise ValueError("The limit is a number of gigabytes above 0.")
    renders = list(_renders(root))
    protected = _protected(root, renders)
    known = _Known(root)
    actions, kept, planned, packing = [], [], set(), {}
    for tag, folder, receipt in renders:
        if tag in protected:
            kept.append({"tag": tag, "why": protected[tag]})
            continue
        sha = _hash(folder / RECEIPT)
        stored = _packed(folder, sha)["files"]
        paths, shas, foreign = [], [], []
        for rel in _listed(receipt):
            path = folder / rel
            if not _file(root, path):
                continue
            item = stored.get(rel)
            found = item["sha256"] if item and item["sha256"] == _hash(path) else known.of(path, rel, receipt, sha)
            if found:
                paths.append(path)
                shas.append(found)
            else:
                foreign.append(rel)
        if foreign:
            kept.append({"tag": tag, "why": "changed or not written by PawMusic", "files": foreign})
        if paths:
            new = 0
            for path, found in zip(paths, shas):
                if found not in planned and not _pack_path(root, found).is_file():
                    new += int(path.stat().st_size * PACKED_SHARE)
                planned.add(found)
                packing.setdefault(tag, {})[path.relative_to(folder).as_posix()] = (found, path.stat().st_size)
            actions.append(_action("pack", root, paths, _size(paths) - new, tag=tag))
        if drop:
            gone = _droppable(root, folder, receipt)
            if gone["why"]:
                kept.append({"tag": tag, "why": gone["why"]})
            elif gone["files"]:
                actions.append({"kind": "drop", "tag": tag, "files": gone["files"], "bytes": gone["bytes"],
                                "marks": [[sha]]})
    store = _Holders(root, renders, packing)
    for action in actions:
        if action["kind"] == "drop":
            action["frees"] = store.release(action["tag"], action["files"])
    for kind, paths in (("unused", _unused_packs(root)), ("mixes", _unused_mixes(root)),
                        ("cache", _stale_cache(root, renders, protected)), ("checks", _old_checks(root)),
                        ("history", [path for group in _old_follow(root) for path in group])):
        if paths:
            actions.append(_action(kind, root, paths, _size(paths)))
    known.save()
    uses = usage(root)["total"]
    frees = sum(a["frees"] for a in actions)
    limited = []
    if not drop and limit_gb is not None:
        excess = uses - frees - limit_gb * GB
        spare = min(_processed_bytes(root), max(0, int(excess)))
        if spare:
            actions.append({"kind": "processed", "files": [], "bytes": spare, "frees": spare, "marks": []})
            frees += spare
        limited = _limit_drops(root, renders, protected, store, excess - spare)
    identity = json.dumps([[a["kind"], a.get("tag"), a["marks"]] for a in actions]
                          + [drop, limit_gb, [item["tag"] for item in limited]], sort_keys=True)
    for action in actions:
        action.pop("marks")
    return {"id": hashlib.sha256(identity.encode()).hexdigest()[:16], "actions": actions, "kept": kept,
            "limit_drops": limited, "frees": frees + sum(item["frees"] for item in limited), "uses": uses, "drop": drop,
            "limit_gb": limit_gb, "default_limit_gb": default_limit_gb(root)}


class _Holders:
    """Which track files hold each pack; a pack makes room only when the last one lets go."""

    def __init__(self, root: Path, renders: list, packing: dict | None = None):
        self.root = root
        self.files: dict[str, dict] = {}
        self.holders: dict[str, set] = {}
        for tag, folder, _receipt in renders:
            mine = {rel: (item["pack"], item["bytes"]) for rel, item in _packed(folder)["files"].items() if item.get("pack")}
            mine.update((packing or {}).get(tag, {}))
            self.files[tag] = mine
            for rel, (sha, _size) in mine.items():
                self.holders.setdefault(sha, set()).add((tag, rel))

    def can_free(self, tag: str, rels: list[str], tags: set) -> bool:
        shas = [self.files[tag][rel][0] for rel in rels if rel in self.files[tag]]
        return any(all(holder in tags for holder, _rel in self.holders[sha]) for sha in shas)

    def release(self, tag: str, rels: list[str]) -> int:
        freed = 0
        for rel in rels:
            sha, size = self.files[tag].get(rel, (None, 0))
            holders = self.holders.get(sha)
            if not holders:
                continue
            holders.discard((tag, rel))
            if not holders:
                pack = _pack_path(self.root, sha)
                freed += pack.stat().st_size if pack.is_file() else int(size * PACKED_SHARE)
        return freed


def _droppable_renders(root: Path, renders: list, protected: dict, holders: _Holders) -> list:
    """The renders a limit may take track files from and make room by it, oldest first."""
    found = []
    for tag, folder, receipt in sorted(renders, key=lambda item: (item[1] / RECEIPT).stat().st_mtime):
        if tag in protected:
            continue
        gone = _droppable(root, folder, receipt)
        if not gone["why"] and gone["files"]:
            found.append((tag, folder, gone))
    tags = {tag for tag, _folder, _gone in found}
    return [item for item in found if holders.can_free(item[0], item[2]["files"], tags)]


def _limit_drops(root: Path, renders: list, protected: dict, holders: _Holders, excess: float) -> list[dict]:
    """The renders a limit would take track files from, oldest first."""
    drops = []
    for tag, _folder, gone in _droppable_renders(root, renders, protected, holders):
        if excess <= 0:
            break
        frees = holders.release(tag, gone["files"])
        drops.append({"tag": tag, "bytes": gone["bytes"], "frees": frees})
        excess -= frees
    return drops


# ---- changing things --------------------------------------------------------


def _pack(root: Path, tag: str, folder: Path, result: dict, verified: set, stop=None) -> None:
    receipt = _read_json(folder / RECEIPT)
    receipt_sha = _hash(folder / RECEIPT)
    opened = _last_seen(root, tag)
    for rel in _listed(receipt):
        if stop and stop():
            return
        # Someone opened it since this run began, so the rest of it stays as it is.
        if _last_seen(root, tag) != opened:
            return
        path = folder / rel
        if not _file(root, path):
            continue
        done = _packed(folder, receipt_sha)["files"].get(rel)
        sha = _hash(path)
        # A file this module brought back, or left behind when stopped, is already known.
        known = bool(done and done["sha256"] == sha)
        if not known and _ours(path, rel, receipt) != sha:
            continue
        layout = _layout(path)
        if known and done.get("dropped"):
            with _folder_locked(folder):
                if _hash(folder / RECEIPT) == receipt_sha and _hash(path) == sha:
                    _remove(path, result, root)
            continue
        _store(root, path, layout, sha, verified)
        with _folder_locked(folder):
            if _last_seen(root, tag) != opened:
                return
            if _hash(folder / RECEIPT) != receipt_sha or _hash(path) != sha:
                continue
            packed = _packed(folder, receipt_sha)
            packed["files"][rel] = {"sha256": sha, "bytes": layout["size"], "frames": layout["frames"],
                                    "channels": layout["channels"], "pack": sha}
            _write_json(folder / PACKED, packed)
            try:
                path.unlink()
            except OSError:
                result["failed"].append({"tag": tag, "file": rel, "why": "open in another program"})
                continue
        result["freed"] += layout["size"]


def _remove(path: Path, result: dict, root: Path) -> None:
    if not _file(root, path):
        return
    size = path.stat().st_size
    try:
        path.unlink()
    except OSError:
        result["failed"].append({"file": path.relative_to(root).as_posix(), "why": "open in another program"})
        return
    result["freed"] += size


def _clear_leftovers(root: Path) -> None:
    """Half-written packs and scratch songs of a run that was stopped."""
    old = time.time() - 3600
    store = root / STORE
    if _inside(root, store) and store.is_dir():
        for path in store.glob(".*.tmp"):
            if _file(root, path) and path.stat().st_mtime < old:
                path.unlink(missing_ok=True)
    scratch = root / SCRATCH
    if _inside(root, scratch) and scratch.is_dir():
        for path in scratch.iterdir():
            if _inside(root, path) and path.stat().st_mtime < old:
                shutil.rmtree(path, ignore_errors=True)


def _run(root: Path, actions: list[dict], stop=None) -> dict:
    result = {"freed": 0, "failed": [], "done": []}
    verified: set = set()
    folders = {tag: folder for tag, folder, _receipt in _renders(root)}
    store_before = sum(info.st_size for _path, info in _walk(root / STORE))
    for action in actions:
        if stop and stop():
            break
        try:
            if action["kind"] == "pack":
                _pack(root, action["tag"], folders[action["tag"]], result, verified, stop)
            elif action["kind"] == "drop":
                _drop(root, action["tag"], folders[action["tag"]], result, verified, stop)
            elif action["kind"] == "history":
                for name in action["files"]:
                    # Looked at again: a state may have been kept anew since the list was made.
                    if _unused(root / name, root):
                        _remove(root / name, result, root)
            else:
                for name in action["files"]:
                    _remove(root / name, result, root)
        except StorageBusy as exc:
            result["failed"].append({"tag": action.get("tag"), "why": str(exc)})
            continue
        except OSError as exc:
            result["failed"].append({"tag": action.get("tag"), "why": str(exc)})
            break  # a full or failing disk: stop before anything else is touched
        except Unrebuildable as exc:
            result["failed"].append({"tag": action.get("tag"), "why": str(exc)})
            continue
        result["done"].append({"kind": action["kind"], "tag": action.get("tag")})
    # What the packs took is not free.
    result["freed"] -= max(0, sum(info.st_size for _path, info in _walk(root / STORE)) - store_before)
    return result


def clean(root: Path, plan_id: str, *, drop: bool = False, limit_gb: float | None = None, stop=None) -> dict:
    """Carry out a listed cleanup. A list that no longer fits the song changes nothing."""
    root = Path(root).resolve()
    stop = stop or (lambda: _wait_while_held(root))
    with _song_locked(root):
        current = plan(root, drop=drop, limit_gb=limit_gb)
        if current["id"] != plan_id:
            raise StalePlan("The song changed since that list was made. List again.")
        _save_settings(root, auto=True, **({} if limit_gb is None else {"limit_gb": limit_gb}))
        _clear_leftovers(root)
        result = _run(root, current["actions"], stop)
        if limit_gb is not None:
            _enforce_limit(root, result, stop, {item["tag"] for item in current["limit_drops"]})
    return result


def _waits(root: Path) -> bool:
    """A song with renders from before file hashes is left as it is until its first cleanup is confirmed."""
    return not settings(root)["auto"] and any(receipt is None or "files" not in receipt
                                              for _tag, _folder, receipt in _renders(root))


def tidy(root: Path, stop=None) -> dict | None:
    """The cleanup that runs on its own: only lossless steps, and drops only past a chosen limit."""
    root = Path(root).resolve()
    chosen = settings(root)
    if _waits(root):
        return None
    with _song_locked(root):
        _clear_leftovers(root)
        listed = plan(root)
        result = _run(root, [a for a in listed["actions"] if a["kind"] in ("pack", "mixes")], stop)
        if chosen["limit_gb"]:
            _enforce_limit(root, result, stop)
    return result


def _enforce_limit(root: Path, result: dict, stop=None, listed: set | None = None) -> None:
    """Oldest first, make room up to the chosen limit from what can be made again."""
    limit = settings(root)["limit_gb"]
    if not limit:
        return
    def over() -> bool:
        return usage(root)["total"] > limit * GB
    if not over():
        return
    renders = list(_renders(root))
    protected = _protected(root, renders)
    for path in sorted(_stale_cache(root, renders, protected) + _old_checks(root), key=lambda p: p.stat().st_mtime):
        if not over() or (stop and stop()):
            return
        _remove(path, result, root)
    if over() and not (stop and stop()):
        result["freed"] += _prune_processed(root, usage(root)["total"] - limit * GB)
    for tag, folder, _gone in _droppable_renders(root, renders, protected, _Holders(root, renders)):
        if not over() or (stop and stop()):
            return
        if listed is not None and tag not in listed:
            continue
        try:
            _drop(root, tag, folder, result, set(), stop)
        except (StorageBusy, Unrebuildable) as exc:
            result["failed"].append({"tag": tag, "why": str(exc)})
        except OSError as exc:
            result["failed"].append({"tag": tag, "why": str(exc)})
            break  # a full or failing disk: stop before anything else is touched
    else:
        # His history, which nothing can make again: last, and in a cleanup only what its list named.
        if listed is None and over():
            excess = usage(root)["total"] - limit * GB
            for group in _old_follow(root):
                if excess <= 0 or (stop and stop()):
                    break
                for path in group:
                    if _unused(path, root):
                        before = result["freed"]
                        _remove(path, result, root)
                        excess -= result["freed"] - before
    if over():
        result["over_limit"] = True


def total_limit() -> int:
    """For every song together, the most that the track caches and version mixes may hold."""
    try:
        return int(float(os.environ["PAWMUSIC_CACHE_TOTAL_GB"]) * GB)
    except (KeyError, ValueError):
        return TOTAL_GB * GB


def _processed_bytes(root: Path) -> int:
    base = root / ".paw_cache" / "processed"
    if not _inside(root, base):
        return 0
    return sum(info.st_size for _path, info in _walk(base) if info.st_nlink == 1)


def _prune_processed(root: Path, excess: float) -> int:
    """Export's reusable audio is trimmed by its own module, which keeps what was used last."""
    held = _processed_bytes(root)
    if excess <= 0 or not held:
        return 0
    import processed

    return processed.prune(root, max(0, int(held - excess)))


def _prune_follow(roots: list, room: int) -> int:
    """Follow's private copies are removed by their owner alone, which knows when Studio plays them."""
    copied = [root for root in roots if (root / ".pawmusic" / "follow").is_dir()]
    if not copied:
        return 0
    import processed

    share = max(0, room) // len(copied)
    return sum(processed.prune_follow(root, share) for root in copied)


def _last_used(root: Path) -> float:
    """When Studio last had the song open, or anything last made or read its renders and export audio."""
    paths = [root / "song.json", root / USED, *(root / "renders").glob(f"*/{RECEIPT}")]
    paths += [path for base in (root / SEEN, root / ".paw_cache" / "processed") for path, _info in _walk(base)]
    return max((path.stat().st_mtime for path in paths if path.is_file()), default=0.0)


def trim_all(roots: list, limit: int | None = None, current: Path | None = None) -> int:
    """Past the limit over all songs, the song used longest ago gives up what is made again, all of it,
    before a more recent one gives up anything. The song that is open now comes last."""
    limit = total_limit() if limit is None else limit
    current = Path(current).resolve() if current else None
    if current and _inside(current, current / USED):
        with contextlib.suppress(OSError):
            (current / USED).parent.mkdir(parents=True, exist_ok=True)
            (current / USED).touch()
    held, counted, ready, mirrored = 0, set(), [], {}

    def size_of(root: Path, base: Path, left_out: tuple = ()) -> int:
        size = 0
        for path, info in _walk(base):
            if not _inside(root, base) or path.parts[len(base.parts)] in left_out:
                continue
            if info.st_ino and (info.st_dev, info.st_ino) in counted:
                continue
            counted.add((info.st_dev, info.st_ino))
            size += info.st_size
        return size

    for root in dict.fromkeys(Path(item).resolve() for item in roots):
        if not (root / "song.json").is_file():
            continue
        held += size_of(root, root / ".paw_cache", ("undo", "range_takes")) + size_of(root, root / ".pawmusic" / "objects")
        if not _waits(root):
            ready.append(root)
    for root in ready:
        follow = root / ".pawmusic" / "follow"
        mirrored[root] = sum(size_of(root, follow / name / "song" / ".paw_cache") for name in ("live", "render"))
    held += sum(mirrored.values())
    freed = {"freed": 0, "failed": []}
    for root in sorted(ready, key=lambda item: (item == current, _last_used(item))):
        if held <= limit:
            break
        with contextlib.suppress(StorageBusy), _song_locked(root):
            renders = list(_renders(root))
            spare = _stale_cache(root, renders, _protected(root, renders)) + _unused_mixes(root) + _old_checks(root)
            for path in sorted(spare, key=lambda item: item.stat().st_mtime):
                if held <= limit:
                    break
                before = freed["freed"]
                _remove(path, freed, root)
                held -= freed["freed"] - before
            cut = _prune_processed(root, held - limit)
            freed["freed"] += cut
            held -= cut
        if held > limit:
            cut = _prune_follow([root], mirrored[root] - (held - limit))
            freed["freed"] += cut
            held -= cut
    return freed["freed"]


# ---- recipes ----------------------------------------------------------------


def fingerprint() -> str:
    """Which code and libraries make the sound."""
    import daw
    import scipy
    import soundfile

    parts = [daw._engine_source_hash(), np.__version__, scipy.__version__, soundfile.__libsndfile_version__,
             platform.machine(), sys.platform]
    try:
        parts.append(daw._core_host().core_sha256())
    except Exception:
        parts.append("no core")
    presets = Path(daw.__file__).resolve().parents[1] / "presets"
    for path in sorted(presets.rglob("*.json")):
        parts.append(path.read_text(encoding="utf-8-sig"))
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]


def _chains(song: dict) -> list:
    chains = [track.get("fx") for track in (song.get("tracks") or {}).values()]
    chains += [bus.get("chain") for bus in (song.get("returns") or {}).values()]
    chains.append((song.get("master") or {}).get("fx"))
    return [chain for chain in chains if chain]


def _hosts_plug_in(chain) -> bool:
    import daw
    import perform

    if isinstance(chain, str):
        chain = daw.BUILTIN_CHAINS[chain] if chain in daw.BUILTIN_CHAINS else perform.preset("chains", chain)["stages"]
    return any(isinstance(stage, dict) and ("vst" in stage or "vst_path" in stage) for stage in chain)


def _sounds(root: Path, song: dict) -> tuple[list[str], str | None]:
    """The audio files of the song that a render reads, and why it may not be made again exactly."""
    names, why = [], None
    for tid, track in (song.get("tracks") or {}).items():
        kind = (track.get("engine") or {}).get("type")
        if kind in ("vst3", "sfz", "paw"):
            why = why or f"{tid} plays an instrument that may sound different each time"
        if track.get("kind") != "midi":
            names += [track.get("source"), *project.own_sources(track)]
    if any(map(_hosts_plug_in, _chains(song))):
        why = why or "uses a plug-in that may sound different each time"
    for chain in _chains(song):
        if isinstance(chain, list):
            names += [stage["file"] for stage in chain if isinstance(stage, dict) and stage.get("file") and "fx" in stage and str(stage["fx"]).startswith("paw:")]
    reference = (song.get("master") or {}).get("reference") or {}
    if isinstance(reference, dict) and reference.get("path"):
        names.append(reference["path"])
    relative = []
    for name in dict.fromkeys(n for n in names if n):
        path = Path(str(name))
        if path.is_absolute() or ".." in path.parts or not _file(root, root / path):
            why = why or "reads a file outside the song"
            continue
        relative.append(path.as_posix())
    return relative, why


def _git_bytes(root: Path, *args: str, data: bytes | None = None, index: Path | None = None) -> bytes:
    """A Git call that fails or times out means this render cannot be given up."""
    import versions

    try:
        return versions._git_bytes(root, *args, data=data, index=index).stdout
    except RuntimeError as exc:
        raise Unrebuildable(f"The recipe could not be kept or read: {exc}") from exc


def _git(root: Path, *args: str, data: bytes | None = None, index: Path | None = None) -> str:
    return _git_bytes(root, *args, data=data, index=index).decode().strip()


def _tree(root: Path, entries: dict[str, str]) -> str:
    """A Git tree of the given path: blob pairs, pinned under refs that no checkout or commit moves."""
    with tempfile.TemporaryDirectory() as work:
        index = Path(work) / "index"
        lines = "".join(f"100644 {blob}\t{path}\n" for path, blob in sorted(entries.items()))
        _git(root, "update-index", "--add", "--index-info", data=lines.encode(), index=index)
        tree = _git(root, "write-tree", index=index)
    _git(root, "update-ref", RECIPE_REFS + tree, tree)
    return tree


def capture(root: Path, song: dict, options: dict) -> dict:
    """The recipe for a render of this song state: what to render, and with what."""
    root = Path(root).resolve()
    recipe: dict = {"engine": fingerprint(), "options": options}
    if not (root / ".git").is_dir():
        return {**recipe, "why": "the song has no history to keep it in"}
    sounds, why = _sounds(root, song)
    midi = [t["source"] for t in (song.get("tracks") or {}).values() if t.get("kind") == "midi"]
    if any(Path(name).is_absolute() or ".." in Path(name).parts or not _file(root, root / name) for name in midi):
        why = why or "reads a file outside the song"
        midi = []
    stored, patches = plugin_paths.detached(song)  # saved sounds are kept once, by name, as the song keeps them
    entries = {"song.json": _git(root, "hash-object", "-w", "--stdin", "--no-filters",
                                 data=(json.dumps(stored, indent=2) + "\n").encode())}
    for name, data in patches.items():
        entries[name] = _git(root, "hash-object", "-w", "--stdin", "--no-filters", data=data)
    if midi:
        blobs = _git(root, "hash-object", "-w", "--no-filters", "--", *midi).split()
        entries.update(zip((Path(name).as_posix() for name in midi), blobs))
    recipe["tree"] = _tree(root, entries)
    recipe["audio"] = {name: _hash(root / name) for name in sounds}
    named = {name: {"sha256": sha, "bytes": (root / name).stat().st_size}
             for name, sha in recipe["audio"].items() if recordings.owns(name)}
    if named:
        recipe["recordings"] = named
    if why:
        recipe["why"] = why
    return recipe


def _flac_kept(root: Path, folder: Path, receipt: dict) -> bool:
    """Whether master.flac is still the file this render wrote, so it can stand for the finished song."""
    written = ((receipt.get("files") or {}).get("master.flac") or {}).get("sha256")
    path = folder / "master.flac"
    return bool(written) and _file(root, path) and _hash(path) == written


def _droppable(root: Path, folder: Path, receipt: dict) -> dict:
    """Which packed files of a render may be given up for its recipe, or why none."""
    recipe = (receipt or {}).get("recipe")
    none = {"files": [], "bytes": 0}
    if not recipe or not recipe.get("tree"):
        return {**none, "why": "rendered before PawMusic kept recipes"}
    if recipe.get("why"):
        return {**none, "why": recipe["why"]}
    if not _full(receipt):
        return {**none, "why": "a partial or range render"}
    packed = _packed(folder)
    if packed.get("unprovable") == fingerprint():
        return {**none, "why": "a rebuild did not match it"}
    flac = _flac_kept(root, folder, receipt)
    files, size = [], 0
    for rel in _listed(receipt):
        # The finished song stays exactly as it is, in one form or the other.
        if rel == "master.wav" and not flac:
            continue
        item = packed["files"].get(rel)
        if (item and item.get("dropped")) or not (item or (folder / rel).is_file()):
            continue
        files.append(rel)
        size += item["bytes"] if item else (folder / rel).stat().st_size
    return {"files": files, "bytes": size, "why": None}


def _as_rendered(root: Path, name: str, sha: str) -> None:
    """Refuse to go on without a sound file as the render heard it, saying whether it is gone or changed."""
    source = root / name
    if recordings.owns(name) and not source.is_file():
        raise Unrebuildable(f"Recording {source.name} is missing from the song's recordings folder. "
                            "Copy it back and try again; nothing was changed.")
    if not _file(root, source) or _hash(source) != sha:
        raise Unrebuildable(f"{name} has changed since this render.")


@contextmanager
def _rebuilt(root: Path, recipe: dict):
    """Render the recipe in a private folder inside the song and hand over the render folder."""
    import daw

    base = root / SCRATCH
    if not _inside(root, base):
        raise Unrebuildable("The work folder is a link.")
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=base))
    try:
        listing = _git(root, "ls-tree", "-r", "-z", recipe["tree"])
        for line in filter(None, listing.split("\0")):
            meta, name = line.split("\t", 1)
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise Unrebuildable("The recipe names a file outside the song.")
            target = work / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_git_bytes(root, "cat-file", "blob", meta.split()[2]))
        for name, sha in (recipe.get("audio") or {}).items():
            target = work / name
            if target.is_file():
                continue
            _as_rendered(root, name, sha)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, target)
        try:
            receipt = daw.render_song(work, tag="rebuild", use_cache=False, encode_flac=False,
                                      measure_loudness=False, **recipe.get("options", {}))
        except OSError:
            raise
        except Exception as exc:
            raise Unrebuildable(f"It could not be rendered again: {exc}") from exc
        if receipt.get("partial") or receipt.get("track_errors"):
            raise Unrebuildable("Some tracks could not be rendered again.")
        yield work / "renders" / "rebuild"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _drop(root: Path, tag: str, folder: Path, result: dict, verified: set, stop=None) -> None:
    """Give up a render's track files once a rebuild from its recipe matches every one."""
    _pack(root, tag, folder, result, verified, stop)
    if stop:
        stop()
    receipt = _read_json(folder / RECEIPT)
    receipt_sha = _hash(folder / RECEIPT)
    gone = _droppable(root, folder, receipt)
    if gone["why"]:
        raise Unrebuildable(gone["why"])
    packed = _packed(folder, receipt_sha)
    files = [rel for rel in gone["files"] if rel in packed["files"] and not (folder / rel).is_file()]
    if not files:
        return
    recipe = receipt["recipe"]
    # The recordings Git keeps go into the recipe too: once the track files are gone, they are needed.
    # Before the rebuild, so that a Git that cannot take them costs no rendering. Those in recordings/
    # stay out of Git: nothing deletes one on its own, and the recipe names it by hash.
    audio = recipe.get("audio") or {}
    for name, sha in audio.items():
        _as_rendered(root, name, sha)
    tree = recipe["tree"]
    copied = [name for name in audio if not recordings.owns(name)]
    if copied:
        entries = {}
        for line in filter(None, _git(root, "ls-tree", "-r", "-z", tree).split("\0")):
            meta, name = line.split("\t", 1)
            entries[name] = meta.split()[2]
        # One call each: Git's time limit is per call.
        entries.update({name: _git(root, "hash-object", "-w", "--no-filters", "--", name) for name in copied})
        tree = _tree(root, entries)
    if not packed.get("proven"):
        with _rebuilt(root, recipe) as made:
            differs = [rel for rel in files if not (made / rel).is_file() or _hash(made / rel) != packed["files"][rel]["sha256"]]
        if differs:
            with _folder_locked(folder):
                packed["unprovable"] = fingerprint()
                _write_json(folder / PACKED, packed)
            raise Unrebuildable("A rebuild did not match " + ", ".join(differs) + "; the files stay.")
    with _folder_locked(folder):
        if _hash(folder / RECEIPT) != receipt_sha:
            return
        if "master.wav" in files and not _flac_kept(root, folder, receipt):
            files.remove("master.wav")
        released = []
        for rel in files:
            released.append(packed["files"][rel]["pack"])
            packed["files"][rel].update(pack=None, dropped=True)
        packed.update(proven=True, tree=tree)
        _write_json(folder / PACKED, packed)
    referenced = _referenced_packs(root)
    for sha in set(released):
        if sha and referenced is not None and sha not in referenced:
            _remove(_pack_path(root, sha), result, root)


def restore(root: Path, tag: str, rels: list[str] | None = None) -> dict:
    """Bring track files back. Packed ones are exact; dropped ones are rendered again."""
    root = Path(root).resolve()
    folder = root / "renders" / tag
    if not _inside(root, folder) or not (folder / PACKED).is_file():
        return {"restored": [], "differs": []}
    files = _packed(folder)["files"]
    if all(files[rel].get("pack") for rel in (rels or files) if rel in files and not (folder / rel).exists()):
        # Unpacking removes nothing, so it need not wait for a running cleanup to end.
        with contextlib.suppress(FileNotFoundError):
            return _restore(root, tag, folder, rels)
    with _song_locked(root, wait_s=600):
        return _restore(root, tag, folder, rels)


def _restore(root: Path, tag: str, folder: Path, rels: list[str] | None) -> dict:
    done = {"restored": [], "differs": []}
    receipt_sha = _hash(folder / RECEIPT)
    packed = _packed(folder, receipt_sha)
    files = packed["files"]
    want = [rel for rel in (rels or files) if rel in files and not (folder / rel).exists()]
    if not want:
        return done
    seen(root, tag)
    stored = [rel for rel in want if files[rel].get("pack")]
    parts: dict[str, Path] = {}
    try:
        for rel in want:
            target = folder / rel
            if not _inside(root, target):
                raise OSError(f"{rel} is a link; nothing was written there.")
            target.parent.mkdir(parents=True, exist_ok=True)
            handle, name = tempfile.mkstemp(dir=target.parent, prefix=".restore-", suffix=".tmp")
            os.close(handle)
            parts[rel] = Path(name)

        def unpack(rel: str) -> None:
            if _unpack(_pack_path(root, files[rel]["pack"]), parts[rel]) != files[rel]["sha256"]:
                raise OSError(f"The packed copy of {rel} is damaged.")

        with ThreadPoolExecutor(min(4, max(1, (os.cpu_count() or 2) // 2))) as pool:
            list(pool.map(unpack, stored))
        dropped = [rel for rel in want if rel not in stored]
        if dropped:
            recipe = dict(_read_json(folder / RECEIPT)["recipe"], tree=packed["tree"])
            with _rebuilt(root, recipe) as made:
                for rel in dropped:
                    if not (made / rel).is_file():
                        raise Unrebuildable(f"Rendering again did not make {rel}.")
                    shutil.copyfile(made / rel, parts[rel])
                    sha = _hash(parts[rel])
                    if sha != files[rel]["sha256"]:
                        done["differs"].append(rel)
                        files[rel]["sha256"] = sha
        with _folder_locked(folder):
            if _hash(folder / RECEIPT) != receipt_sha:
                raise StorageBusy(f"{tag} was rendered again meanwhile.")
            if dropped:
                _write_json(folder / PACKED, packed)
            for rel in want:
                if not (folder / rel).exists():
                    os.replace(parts[rel], folder / rel)
                    done["restored"].append(rel)
    finally:
        for part in parts.values():
            part.unlink(missing_ok=True)
    return done


def released(folder: Path) -> None:
    """Forget what was packed: the folder holds a new render."""
    Path(folder, PACKED).unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="See and reduce what a song folder uses")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("usage")
    p.add_argument("song_dir", type=Path)
    p = sub.add_parser("list")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--drop", action="store_true", help="Also list track files that a recipe can make again")
    p.add_argument("--limit-gb", type=float, default=None)
    p = sub.add_parser("clean")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--plan", required=True, help="The id that list printed")
    p.add_argument("--drop", action="store_true")
    p.add_argument("--limit-gb", type=float, default=None)
    for name in ("keep", "unkeep", "restore"):
        p = sub.add_parser(name)
        p.add_argument("song_dir", type=Path)
        p.add_argument("tag")
    p = sub.add_parser("tidy")
    p.add_argument("song_dir", type=Path)
    args = parser.parse_args(argv)
    if args.cmd == "usage":
        out = usage(args.song_dir)
    elif args.cmd == "list":
        out = plan(args.song_dir, drop=args.drop, limit_gb=args.limit_gb)
    elif args.cmd == "clean":
        out = clean(args.song_dir, args.plan, drop=args.drop, limit_gb=args.limit_gb)
    elif args.cmd == "tidy":
        out = tidy(args.song_dir) or {"skipped": True}
    elif args.cmd == "restore":
        out = restore(args.song_dir, args.tag)
    else:
        out = {"keep": keep(args.song_dir, args.tag, args.cmd == "keep")}
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
