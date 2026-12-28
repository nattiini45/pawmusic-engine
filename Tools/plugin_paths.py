"""External instrument and effect files must be trusted by the operator, never by a song.

A VST3 instrument (engine["state"]) or effect stage (stage["state"]) may also
carry the plug-in's saved sound: the plug-in's own state as .vstpreset bytes.
The song folder keeps those bytes in patches/<sha256>.vstpreset and song.json
names only the checksum. A loaded song holds them again as state["data"], so
renders, locks and versions see the sound itself; detached() takes them out
when the song is saved. Patch files are written once and never changed or
removed here. checked_engine() refuses a state that is missing, malformed,
oversized, altered after capture or not a .vstpreset before any plug-in loads;
vst_host.apply_state() then refuses it if the plug-in's VST3 class differs.
"""

from __future__ import annotations

import base64
import binascii
import copy
import functools
import hashlib
import json
import os
from pathlib import Path
import platform
import plistlib
import re
import struct
import sys

import layout

SETTING = "PAWMUSIC_TRUSTED_PLUGIN_DIRS"
# The sound banks PawMusic's own setup installs, by the id a song names them with.
BANKS = {
    "piano": "Piano/UprightPianoKW*/*.sfz",
    "nylon-guitar": "Guitar/Meta-Nylon-Guitar/meta-nylon-guitar.sfz",
    "spanish-guitar": "Guitar/SpanishClassicalGuitar-*/*.sfz",
    "electric-guitar": "Electric/EGuitarFSBS-direct*/*bridge*.sfz",
    "finger-bass": "Bass/FreePats-ElectricBass-YR/FingerBassYR*.sfz",
    "picked-bass": "Bass/FreePats-ElectricBass-YR/PickedBassYR*.sfz",
    "violins": "VSCO-CE/ViolinEnsSusVib.sfz",
    "violas": "VSCO-CE/ViolaEnsSusVib.sfz",
    "violas-short": "VSCO-CE/ViolaEnsSpic.sfz",
    "cellos": "VSCO-CE/CelloEnsSusVib.sfz",
    "cellos-pizzicato": "VSCO-CE/CelloEnsPizz.sfz",
    "double-bass": "VSCO-CE/ContrabassSusNV.sfz",
    "french-horns": "VSCO-CE/FHornSus.sfz",
    "flute": "VSCO-CE/FluteSusVib.sfz",
    "harp": "VSCO-CE/Harp.sfz",
    "glockenspiel": "VSCO-CE/Glockenspiel.sfz",
    "orchestra-percussion": "VSCO-CE/GM-StylePerc.sfz",
}
STATE_FORMAT = "vstpreset"
STATE_VERSION = 1
MAX_STATE_BYTES = 8 * 1024 * 1024
STATE_KEYS = {"format", "version", "class_id", "plugin", "params", "sha256", "bytes", "data"}
STATE_PLUGIN_KEYS = {"name", "manufacturer", "version"}
PATCHES = "patches"
PRESET_HEADER = 48
PRESET_CHUNKS = {b"Comp", b"Cont", b"Info", b"Prog"}
MAX_BUNDLE_ENTRIES = 20000
_SHA256 = re.compile(r"[0-9a-f]{64}")


def local_path(value: str | Path) -> Path:
    raw = os.fspath(value)
    path = Path(raw)
    if not path.is_absolute() or raw.startswith(("\\\\", "//")) or "\x00" in raw:
        raise ValueError("Choose an absolute local path in a trusted plug-in folder.")
    if os.name == "nt" and (not re.fullmatch(r"[a-zA-Z]:", path.drive)
                            or any(":" in part or part.endswith((" ", ".")) for part in path.parts[1:])
                            or path.is_reserved()):
        raise ValueError("Choose a local drive path without device names or alternate streams.")
    return path


def roots() -> tuple[Path, ...]:
    values = json.loads(os.environ.get(SETTING, "[]"))
    if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
        raise ValueError(f"{SETTING} must be a JSON list of trusted folders.")
    result = []
    for value in values:
        try:
            root = local_path(local_path(value).resolve(strict=True))
        except (ValueError, RuntimeError, OSError):
            continue  # Disconnected folders cannot grant access.
        if root.is_dir() and root.parent != root:
            result.append(root)
    return tuple(result)


def bank_file(bank: str) -> Path | None:
    """The installed file of one of PawMusic's own sound banks, or None when it is not installed."""
    pattern = BANKS.get(bank)
    if not pattern:
        return None
    found = sorted(path for path in layout.D.glob(pattern) if path.is_file())
    return found[0].resolve() if found else None


def _is_installed_bank(path: Path) -> bool:
    return any(bank_file(bank) == path for bank in BANKS)


def trusted_file(value: str | Path, kind: str, *, bundle: bool = False) -> Path:
    """bundle=True also accepts a VST3 bundle folder (X.vst3/Contents/...) for instruments."""
    if kind not in {"vst3", "sfz"} or not isinstance(value, (str, Path)):
        raise ValueError("Choose a VST3 or SFZ file.")
    raw = os.fspath(value)
    if not raw.startswith(("\\\\", "//")):
        raw = str(Path.cwd() / raw)  # a relative name is read from the working folder
    source = local_path(raw)
    suffix = "." + kind
    if source.suffix.lower() != suffix:
        raise ValueError(f"Expected a {suffix} file.")
    path = local_path(source.resolve(strict=True))
    is_bundle = bundle and kind == "vst3" and path.is_dir()
    if path.suffix.lower() != suffix or not (path.is_file() or is_bundle):
        raise ValueError(f"Expected a regular {suffix} file.")
    if kind == "sfz" and _is_installed_bank(path):
        return path
    # resolve(strict=True) expands both symlinks and Windows junctions.
    # Check actual directory identity as well, including on case-sensitive NTFS.
    for root in roots():
        if path.is_relative_to(root) and path.parents[len(path.parts) - len(root.parts) - 1].samefile(root):
            if is_bundle:
                bundle_payload(path)
            return path
    raise ValueError(f"The {kind.upper()} file is outside the configured trusted plug-in folders; "
                     f"list its folder in {SETTING} (a JSON list of absolute folders).")


def _bundle_arch() -> str:
    machine = platform.machine().lower()
    if sys.platform.startswith("win"):
        return {"amd64": "x86_64-win", "x86_64": "x86_64-win", "arm64": "arm64-win"}.get(machine, machine + "-win")
    if sys.platform.startswith("linux"):
        return {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine) + "-linux"
    raise ValueError("VST3 bundle folders are supported on Windows, Linux and macOS only.")


def _mac_binary(bundle: Path) -> str:
    """The executable a macOS bundle names in Info.plist, or else the bundle's own name."""
    own = bundle.name[: -len(".vst3")]
    info = bundle / "Contents" / "Info.plist"
    try:
        with info.open("rb") as handle:
            name = plistlib.load(handle)["CFBundleExecutable"]
    except Exception:  # absent or unreadable
        return own
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("The VST3 bundle's Info.plist does not name a file in Contents/MacOS.")
    return name


def bundle_payload(bundle: Path) -> Path:
    """The native module of a resolved VST3 bundle folder, after checking nothing in it leads outside.

    Layout (VST3 module format): NAME.vst3/Contents/<arch>/NAME.vst3 on Windows and
    NAME.vst3/Contents/<arch>/NAME.so on Linux; on macOS Contents/MacOS/NAME, or the
    executable Info.plist names. Every entry, link targets included,
    must stay inside the bundle, so a trusted folder cannot point at an untrusted binary.
    """
    bundle = Path(bundle)
    entries = 0

    def unlisted(error: OSError):
        raise ValueError(f"The VST3 bundle cannot be fully checked: {error.strerror}.")

    for folder, dirs, files in os.walk(bundle, followlinks=False, onerror=unlisted):
        for leaf in dirs + files:
            entries += 1
            if entries > MAX_BUNDLE_ENTRIES:
                raise ValueError("The VST3 bundle has too many files to check.")
            item = Path(folder) / leaf
            try:
                target = item.resolve(strict=True)
            except (OSError, RuntimeError):
                raise ValueError(f"The VST3 bundle contains a broken link: {item.relative_to(bundle)}") from None
            if not target.is_relative_to(bundle):
                raise ValueError(f"The VST3 bundle links outside itself: {item.relative_to(bundle)}")
    if sys.platform == "darwin":
        relative = Path("Contents") / "MacOS" / _mac_binary(bundle)
    else:
        suffix = ".vst3" if sys.platform.startswith("win") else ".so"
        relative = Path("Contents") / _bundle_arch() / (bundle.name[: -len(".vst3")] + suffix)
    payload = bundle / relative
    try:
        resolved = payload.resolve(strict=True)
    except (OSError, RuntimeError):
        raise ValueError(f"The VST3 bundle has no {relative.as_posix()} for this computer.") from None
    if not resolved.is_relative_to(bundle) or not resolved.is_file() or resolved.stat().st_size == 0:
        raise ValueError(f"The VST3 bundle has no usable {relative.as_posix()}.")
    return resolved


def plugin_sha256(path: Path) -> str:
    """Content hash of a plug-in file, or of a VST3 bundle's native module and its place in the bundle."""
    path = Path(path)
    target = bundle_payload(path) if path.is_dir() else path
    digest = hashlib.sha256()
    if target != path:
        digest.update(target.relative_to(path).as_posix().encode("utf-8") + b"\0")
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolved_plugin_path(value: str | Path) -> Path:
    """A plug-in path made absolute and resolved the way trusted_file() reads it."""
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw:
        raise ValueError("Choose a VST3 plug-in file.")
    if not Path(raw).is_absolute() and not raw.startswith(("\\\\", "//")):
        raw = str(Path.cwd() / raw)  # a relative name is read from the working folder
    path = local_path(raw)
    try:
        return local_path(path.resolve(strict=True))
    except (OSError, RuntimeError):
        return local_path(path.resolve())


def _vst3_root(path: Path) -> Path:
    """The plug-in file, or the VST3 bundle folder that holds the file inside it."""
    if path.suffix.lower() == ".vst3" and path.is_dir():
        return path
    for parent in path.parents:
        if parent.suffix.lower() == ".vst3":
            return parent
    return path


def same_vst3(first: str | Path | None, second: str | Path | None) -> bool:
    """Whether two paths name the same VST3 plug-in.

    A bundle folder and any file inside it are one plug-in, as are a relative and an absolute path,
    different slashes, and names that differ only in case on Windows.
    """
    if not isinstance(first, (str, Path)) or not isinstance(second, (str, Path)):
        return False
    try:
        left = _vst3_root(_resolved_plugin_path(first))
        right = _vst3_root(_resolved_plugin_path(second))
    except (TypeError, ValueError, OSError, RuntimeError):
        return False
    if os.path.normcase(str(left)) == os.path.normcase(str(right)):
        return True
    try:
        return left.samefile(right)
    except OSError:
        return False


def keep_vst3_settings(engine: dict, previous: dict | None) -> dict:
    """Choosing the VST3 plug-in a track already plays keeps its saved sound and plug-in settings.

    A different plug-in starts fresh; a request that brings its own saved sound or preset keeps that one.
    """
    if not isinstance(engine, dict) or not isinstance(previous, dict):
        return engine
    if engine.get("type") != "vst3" or previous.get("type") != "vst3":
        return engine
    if not same_vst3(engine.get("path"), previous.get("path")):
        return engine
    if "state" in engine:
        return dict(engine)
    if engine.get("preset") not in (None, ""):
        kept = {**previous, **engine}
        kept.pop("state", None)
        if not engine.get("params"):
            kept.pop("params", None)
        kept.pop("param_ids", None)
        return kept
    params = engine.get("params")
    if not params:
        return dict(previous)
    kept = dict(previous)
    kept["params"] = dict(params) if isinstance(params, dict) else params
    if "param_ids" in engine:
        kept["param_ids"] = dict(engine["param_ids"]) if isinstance(engine["param_ids"], dict) else engine["param_ids"]
    return kept


def checked_engine(engine: dict, *, saving: bool = False) -> dict:
    """saving: accept a saved sound whose file is missing, so the rest of a song can still be edited."""
    if not isinstance(engine, dict):
        raise ValueError("The track instrument must be an object.")
    kind = engine.get("type")
    if "state" in engine and kind != "vst3":
        raise ValueError("Only a VST3 instrument can keep a saved plug-in sound.")
    if kind == "sfz" and engine.get("bank") is not None:
        # The bank's name finds it on every computer; the path is for copies of PawMusic that only know paths.
        found = bank_file(str(engine["bank"]))
        if found is not None:
            return {**engine, "path": str(found)}
    if kind in ("vst3", "sfz"):
        checked = {**engine, "path": str(trusted_file(engine.get("path"), kind, bundle=kind == "vst3"))}
        if "state" in engine:
            state_bytes(checked, may_be_missing=saving)
        return checked
    return engine


def engine_to_save(engine: dict) -> dict:
    """The instrument a track being saved keeps.

    A file that is not there yet, or is named from the working folder, stays as
    written. checked_engine() judges it when it loads.
    """
    try:
        checked = checked_engine(engine, saving=True)
    except FileNotFoundError:
        state_bytes(engine, may_be_missing=True)  # a damaged saved sound is still refused
        return engine
    if checked is not engine and not Path(engine["path"]).is_absolute():
        return engine
    return checked


def parse_vstpreset(data: bytes) -> tuple[str, dict[bytes, bytes]]:
    """Return (VST3 class id, chunks) of a .vstpreset, refusing anything malformed."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < PRESET_HEADER + 8:
        raise ValueError("Saved plug-in sound is not a .vstpreset (too short).")
    data = bytes(data)
    magic, version, class_id, list_at = struct.unpack_from("<4si32sq", data, 0)
    if magic != b"VST3" or version != 1:
        raise ValueError("Saved plug-in sound is not a version 1 .vstpreset.")
    if not re.fullmatch(rb"[0-9A-F]{32}", class_id):
        raise ValueError("Saved plug-in sound has no valid VST3 class id.")
    if not PRESET_HEADER <= list_at <= len(data) - 8 or data[list_at:list_at + 4] != b"List":
        raise ValueError("Saved plug-in sound has a damaged chunk list.")
    (count,) = struct.unpack_from("<i", data, list_at + 4)
    if not 1 <= count <= len(PRESET_CHUNKS) or list_at + 8 + 20 * count != len(data):
        raise ValueError("Saved plug-in sound has a damaged chunk list.")
    chunks: dict[bytes, bytes] = {}
    for index in range(count):
        cid, offset, size = struct.unpack_from("<4sqq", data, list_at + 8 + 20 * index)
        if cid not in PRESET_CHUNKS or cid in chunks or size < 0 or not PRESET_HEADER <= offset <= offset + size <= list_at:
            raise ValueError("Saved plug-in sound has a damaged chunk list.")
        chunks[cid] = data[offset:offset + size]
    if b"Comp" not in chunks:
        raise ValueError("Saved plug-in sound has no component state.")
    return class_id.decode("ascii"), chunks


def make_state(data: bytes, plugin: dict | None = None, params: dict | None = None,
               param_ids: dict | None = None) -> dict:
    """Build engine["state"] from a plug-in's .vstpreset bytes.

    params: the named overrides folded into the bytes, kept so forgetting the sound restores them,
    and param_ids their fixed numbers.
    """
    if len(data) > MAX_STATE_BYTES:
        raise ValueError(f"Saved plug-in sound is {len(data)} bytes; the limit is {MAX_STATE_BYTES}.")
    class_id, _ = parse_vstpreset(data)
    info = {key: str(value)[:200] for key, value in (plugin or {}).items() if key in STATE_PLUGIN_KEYS and value is not None}
    return {
        "format": STATE_FORMAT,
        "version": STATE_VERSION,
        "class_id": class_id,
        "plugin": info,
        "params": dict(params or {}),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "data": base64.b64encode(data).decode("ascii"),
        **({"param_ids": dict(param_ids)} if param_ids else {}),
    }


def state_bytes(engine: dict, *, may_be_missing: bool = False) -> bytes | None:
    """The verified .vstpreset bytes of an instrument's or effect stage's saved sound, or None without one."""
    if "state" not in engine:
        return None
    state = engine["state"]
    if not isinstance(state, dict) or set(state) - {"param_ids", "data"} != STATE_KEYS - {"data"}:
        raise ValueError(f"Saved plug-in sound must have exactly: {', '.join(sorted(STATE_KEYS))}.")
    if state["format"] != STATE_FORMAT or state["version"] != STATE_VERSION or isinstance(state["version"], bool):
        raise ValueError(f"Saved plug-in sound must be format {STATE_FORMAT!r} version {STATE_VERSION}.")
    plugin = state["plugin"]
    if not isinstance(plugin, dict) or not set(plugin) <= STATE_PLUGIN_KEYS or not all(isinstance(v, str) for v in plugin.values()):
        raise ValueError("Saved plug-in sound has an invalid plug-in description.")
    folded = state["params"]
    if not isinstance(folded, dict) or not all(isinstance(k, str) and isinstance(v, (str, int, float, bool)) for k, v in folded.items()):
        raise ValueError("Saved plug-in sound has invalid folded params.")
    numbers = state.get("param_ids", {})
    if not isinstance(numbers, dict) or not all(isinstance(k, str) and type(v) is int for k, v in numbers.items()):
        raise ValueError("Saved plug-in sound has invalid parameter numbers.")
    size = state["bytes"]
    if not isinstance(size, int) or isinstance(size, bool) or not 0 < size <= MAX_STATE_BYTES:
        raise ValueError(f"Saved plug-in sound must be 1 to {MAX_STATE_BYTES} bytes.")
    if not isinstance(state["sha256"], str) or not _SHA256.fullmatch(state["sha256"]):
        raise ValueError("Saved plug-in sound has no valid checksum.")
    if "data" not in state:
        if may_be_missing:
            return None
        raise ValueError(f"The saved sound file {patch_name(state['sha256'])} in the song folder is missing or damaged. "
                         "Put it back, restore the track from a version, or capture the sound again.")
    text = state["data"]
    if not isinstance(text, str) or len(text) != 4 * ((size + 2) // 3):
        raise ValueError("Saved plug-in sound data does not match its recorded size.")
    try:
        data = base64.b64decode(text.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError):
        raise ValueError("Saved plug-in sound data is not valid base64.") from None
    if len(data) != size or hashlib.sha256(data).hexdigest() != state["sha256"]:
        raise ValueError("Saved plug-in sound does not match its checksum; it was changed or damaged after capture.")
    class_id, _ = parse_vstpreset(data)
    if class_id != state["class_id"]:
        raise ValueError("Saved plug-in sound names a different VST3 class than its data.")
    return data


# ---- saved sounds as files of the song --------------------------------------


def patch_name(sha256: str) -> str:
    """Where the song folder keeps the saved sound with this checksum."""
    if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
        raise ValueError("Saved plug-in sound has no valid checksum.")
    return f"{PATCHES}/{sha256}.vstpreset"


def _saved(holder) -> dict | None:
    state = holder.get("state") if isinstance(holder, dict) else None
    return state if isinstance(state, dict) and state.get("format") == STATE_FORMAT else None


def holders(node: dict):
    """Every instrument and effect stage that keeps a saved sound, in a song or in one track of it."""
    if not isinstance(node, dict):
        return

    def chain(stages):
        yield from (stage for stage in stages if _saved(stage)) if isinstance(stages, list) else ()

    def channel(value):
        if isinstance(value, dict):
            if _saved(value.get("engine")):
                yield value["engine"]
            yield from chain(value.get("fx"))

    if "tracks" not in node:
        yield from channel(node)
        return
    for track in (node.get("tracks") or {}).values():
        yield from channel(track)
    for bus in (node.get("returns") or {}).values():
        if isinstance(bus, dict):
            yield from chain(bus.get("chain"))
    yield from channel(node.get("master"))


def patch_names(node: dict) -> list[str]:
    """The patch files a song, or one track of it, names."""
    names = set()
    for holder in holders(node):
        sha256 = holder["state"].get("sha256")
        if isinstance(sha256, str) and _SHA256.fullmatch(sha256):
            names.add(patch_name(sha256))
    return sorted(names)


@functools.lru_cache(maxsize=64)  # a song is read many times; a patch file never changes
def _read_patch(path: str, sha256: str, _mtime_ns: int, _size: int) -> str | None:
    data = Path(path).read_bytes()
    return base64.b64encode(data).decode("ascii") if hashlib.sha256(data).hexdigest() == sha256 else None


def fill(root: str | Path, node: dict) -> dict:
    """Put each saved sound back into the loaded song or track, in place, from its file.

    A missing or damaged file leaves the sound named only, so the song still opens and only the
    channel that needs the sound fails.
    """
    for holder in holders(node):
        state = holder["state"]
        sha256 = state.get("sha256")
        if "data" in state or not (isinstance(sha256, str) and _SHA256.fullmatch(sha256)):
            continue
        path = Path(root) / patch_name(sha256)
        try:
            info = path.stat()
            if info.st_size > MAX_STATE_BYTES:
                continue
            text = _read_patch(str(path), sha256, info.st_mtime_ns, info.st_size)
        except OSError:
            continue
        if text is not None:
            state["data"] = text
    return node


def filled(root: str | Path, node: dict) -> dict:
    """fill() on a copy, for a comparison or a checksum that must not change what was passed in."""
    return fill(root, copy.deepcopy(node)) if any(True for _ in holders(node)) else node


def detached(song: dict) -> tuple[dict, dict[str, bytes]]:
    """The song as song.json keeps it, each saved sound named by checksum, and the files it names.

    A sound whose bytes do not match its checksum stays where it is, so that nothing is lost.
    """
    if not any("data" in holder["state"] for holder in holders(song)):
        return song, {}
    out, files = copy.deepcopy(song), {}
    for holder in holders(out):
        state = holder["state"]
        text, sha256 = state.get("data"), state.get("sha256")
        if not isinstance(text, str) or not (isinstance(sha256, str) and _SHA256.fullmatch(sha256)):
            continue
        try:
            data = base64.b64decode(text.encode("ascii"), validate=True)
        except (binascii.Error, UnicodeEncodeError):
            continue
        if hashlib.sha256(data).hexdigest() != sha256:
            continue
        files[patch_name(sha256)] = data
        del state["data"]
    return out, files


def rack_file(name: str, sound: int | None = None) -> Path:
    """Resolve a built-in by registered name only. Never accept a path from the song.
    sound is the revision it plays at; None is the newest installed."""
    import perform
    if not isinstance(name, str) or name not in perform.names():
        raise ValueError("Unknown PawMusic instrument.")
    path = local_path(perform.where(name, sound).resolve(strict=True))
    if not path.is_file() or path.suffix.lower() != ".vst3" or not any(
        path.is_relative_to(base.resolve()) for base in (perform.D / name, perform.ROOT / "build")
    ):
        raise ValueError("PawMusic instrument is outside its rack.")
    return path
