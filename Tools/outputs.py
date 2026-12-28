"""Where a command may write. Checked once, before the command starts.

Inside a song folder only that kind of file's own folder and type, never song.json or a recording; a
note file there may be replaced, and stays one Undo step away. Anywhere else only a new file.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import json
import os
from pathlib import Path

import project

# command: (the field that names where it writes, what it writes there)
OUTPUTS = {
    **{f"midi.{verb}": ("output", "midi") for verb in
       ("abc-to-midi", "from-json", "humanize", "merge", "quantize", "rearrange", "slice", "transpose")},
    "midi.to-json": ("output", "note dump"),
    "midi.split": ("out_dir", "midi parts"),
    "ingest.hum-to-midi": ("output_mid", "midi"),
    "perform.play": ("output", "audio"),
    "perform.chain": ("output", "audio"),
    "machines": ("output", "audio"),
    "compare": ("out", "report"),
    "daw.export-dawproject": ("output", "dawproject"),
    "daw.export-mmp": ("output", "mmp"),
    "samples.pack": ("archive", "archive"),
    "desk.record": ("directory", "folder"),
    "sources.stage": ("directory", "folder"),
    "recover": ("destination", "folder"),
    "project.init": ("song_dir", "folder"),
    "studio.install": ("cache", "folder"),
    "studio.prove": ("cache", "folder"),
    **{f"remote.{verb}": ("state-file", "worker state") for verb in ("start", "stop")},
}
# kind: (file types, folders of a song it may be written to)
_KINDS = {
    "midi": ((".mid", ".midi"), ("midi",)),
    "note dump": ((".json",), ("midi",)),
    "midi parts": (None, ("midi",)),
    "audio": ((".wav", ".flac", ".aif", ".aiff", ".ogg", ".mp3"), ("renders", "stems", "takes", "recordings")),
    "report": ((".json",), ("renders",)),
    "dawproject": ((".dawproject",), ("renders",)),
    "mmp": ((".mmp",), ("renders",)),
}
_PARTS = ("bass.mid", "treble.mid", "ch_*.mid", "voice_*.mid")  # what midi.split names its files


def song_of(path: Path) -> Path | None:
    """The song folder a resolved path lies in."""
    return next((root for root in path.parents if (root / "song.json").is_file()), None)


def _refuse(why: str) -> None:
    raise ValueError(f"{why} Nothing was written. Choose another output.")


def _is_worker_state(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return "url" in data and ("session" in data or "token" in data)
    except (OSError, ValueError, TypeError):
        return False


def check(command: str, value) -> Path | None:
    """Refuse an output the command must not write. Returns the song whose notes it writes, if any."""
    if command not in OUTPUTS or value is None:
        return None
    kind = OUTPUTS[command][1]
    given = Path(value)
    target = Path(os.path.realpath(given))  # through "..", links and, on Windows, other spellings
    root = song_of(target)
    if kind == "worker state":
        if root or target.suffix.lower() != ".json" or (os.path.lexists(target) and not _is_worker_state(target)):
            _refuse(f"{command} keeps its state in its own .json file outside songs, not {given}.")
        return None
    if kind in ("folder", "archive"):
        if root or (kind == "folder" and command != "project.init" and (target / "song.json").is_file()):
            _refuse(f"{command} must not write into a song folder ({given}).")
        if kind == "archive" and os.path.lexists(target):
            _refuse(f"{given} exists.")
        return None
    types, folders = _KINDS[kind]
    if types and target.suffix.lower() not in types:
        _refuse(f"{command} writes {' or '.join(types)} files, not {given.name}.")
    if root is None:
        if (target / "song.json").is_file():
            _refuse(f"{given} is a song folder; write into its {folders[0]}/ folder.")
        if kind == "midi parts":
            taken = [p.name for p in target.iterdir() if any(fnmatch.fnmatch(p.name.lower(), m) for m in _PARTS)] \
                if target.is_dir() else []
            if taken:
                _refuse(f"{given} already holds {', '.join(sorted(taken)[:3])}.")
        elif os.path.lexists(given) or os.path.lexists(target):
            _refuse(f"{given} exists, and outside a song only a new file is written.")
        return None
    parts = [part.casefold() for part in target.relative_to(root).parts]
    inside = parts if kind == "midi parts" else parts[:-1]
    if not inside or inside[0] not in folders:
        _refuse(f"In a song, {command} writes only into {' or '.join(f + '/' for f in folders)}, not {given}.")
    if kind == "midi parts":
        files = [p for p in target.glob("*.mid") if any(fnmatch.fnmatch(p.name.lower(), m) for m in _PARTS)]
    else:
        files = [target] if os.path.lexists(target) else []
    if files and kind not in ("midi", "note dump", "midi parts"):
        _refuse(f"{given} exists, and a command never replaces a file of this kind.")
    if any(path.is_file() and path.stat().st_nlink > 1 for path in files):
        _refuse(f"{given} is also known under another name, which writing would change too.")
    song = project.load_song(root)
    for tid, track in song.get("tracks", {}).items():
        for name in (track["source"], *project.own_sources(track)):
            source = project.resolve_song_asset(root, name)
            if any(source == path or (source.exists() and path.exists() and source.samefile(path)) for path in files):
                if track.get("kind") != "midi":
                    _refuse(f"{given} is the recording of track '{tid}'.")
    return root if kind in ("midi", "midi parts") else None


def _values(registry: dict, argv: list[str]) -> tuple[str, dict] | None:
    """The command of a paw.py call and its fields, read by the same definitions the registry publishes."""
    group, rest = argv[0], argv[1:]
    if group in registry:
        command, fields = group, registry[group]
    else:
        verbs = [op for op in registry if op.startswith(group + ".")]
        shared = [f for f in (registry[verbs[0]] if verbs else []) if f.get("parent")]
        before = argparse.ArgumentParser(add_help=False)
        for f in shared:
            before.add_argument(f["option"], dest=f["key"])
        _, rest = before.parse_known_args(rest)
        if not rest or f"{group}.{rest[0]}" not in registry:
            return None
        command, rest = f"{group}.{rest[0]}", rest[1:]
        fields = [f for f in registry[command] if not f.get("parent")]
        fields = fields + shared
    parser = argparse.ArgumentParser(add_help=False)
    for f in fields:
        if f["option"]:
            kind = {"action": "store_true"} if f["type"] == "flag" else {"nargs": "*"} if f["many"] else {}
            parser.add_argument(f["option"], dest=f["key"], **kind)
        else:
            parser.add_argument(f["key"], nargs="*" if f["many"] else "?")
    found = vars(parser.parse_known_intermixed_args(rest)[0])
    if command.startswith("remote.") and found.get("state-file") is None:
        before_verb = argparse.ArgumentParser(add_help=False)
        before_verb.add_argument("--state-file", dest="state-file")
        found["state-file"] = vars(before_verb.parse_known_args(argv[1:])[0])["state-file"]
    return command, found


def vet(argv: list[str]) -> tuple[str, Path] | None:
    """Check a paw.py call before it starts: (command, song) when it writes a song's note files."""
    if not argv or "-h" in argv or "--help" in argv:
        return None
    import commands

    found = _values(commands.discover(), argv)
    command, fields = found if found else ("", {})
    if command not in OUTPUTS:
        return None
    root = check(command, fields.get(OUTPUTS[command][0]))
    return None if root is None else (command, root)


@contextlib.contextmanager
def one_step(notes: tuple[str, Path] | None):
    """Run a command that writes a song's note files as one Undo step, whole or not at all."""
    if notes is None:
        yield
        return
    command, root = notes
    done = None
    with project.edit_transaction(root, command):
        try:
            yield
        except SystemExit as exc:  # the command's own end, not a failure to take back
            if exc.code not in (None, 0):
                raise
            done = exc
    if done:
        raise done
