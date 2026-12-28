"""Who changed which parts of a song, and taking one step back without touching anybody else's work.

Edits are not operations here. Every edit saves the whole song, as before; this module compares the song
before and after it, and keeps the parts that differ and who made them, one line per step in
.pawmusic/history/steps.jsonl. Taking a step back puts those parts back as they were, and only those.

  step   {"n", "id", "at", "kind", "by", "label", "targets", "parts", "song", "to"}
  kind   edit    an ordinary change (a restore or a branch switch is one too)
         undo    takes back the writer's own last step        (targets: that step)
         redo    takes back an undo                           (targets: that undo)
         revert  takes back chosen steps, anybody's           (targets: those steps)
         drop    a step whose files are damaged, never offered again
  by     {"kind": "person"}, {"kind": "agent", "name": "Codex"}, {"kind": "cli"} (the command line and
         the engine's own callers), {"kind": "outside"} (another program) or {"kind": "earlier"} (a history
         from before steps had names)
  parts  [key, before, after] for each part that differs; a key is a list such as ["track", "bass", "fx"]

A step stands unless a standing later step takes it back.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import safe_save

FOLDER = ".pawmusic/history"
LOG = FOLDER + "/steps.jsonl"
BLOBS = FOLDER + "/blobs"
_INLINE = 2000  # a longer value is kept in a file named by its hash


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"

    def __deepcopy__(self, memo):
        return self


MISSING = _Missing()


class Conflict(Exception):
    """A part was changed again after the step that is being taken back."""

    def __init__(self, key: tuple, reason: str = "changed"):
        super().__init__(f"{key}: {reason}")
        self.key, self.reason = key, reason


class Refused(RuntimeError):
    """Taking a step back is not certain to leave everyone's work as it is, so nothing was changed."""


class Damaged(RuntimeError):
    """A file a step needs is missing or does not hold what its name says."""


# ---- who is writing --------------------------------------------------------

_ACTOR: ContextVar = ContextVar("song_writer", default=None)
ACTOR_ENV = "PAWMUSIC_ACTOR"
KINDS = ("person", "agent", "cli", "outside", "earlier")


def clean_actor(by: Any) -> dict[str, str] | None:
    if not isinstance(by, dict) or by.get("kind") not in KINDS:
        return None
    out = {"kind": str(by["kind"])}
    for key in ("name", "id"):
        if isinstance(by.get(key), str) and by[key].strip():
            out[key] = by[key].strip()[:80]
    return out


def actor() -> dict[str, str]:
    """Who the running edit is made by. Said by the caller, by the parent process, or the command line."""
    held = _ACTOR.get()
    if held:
        return held
    try:
        inherited = clean_actor(json.loads(os.environ.get(ACTOR_ENV) or ""))
    except ValueError:
        inherited = None
    return inherited or {"kind": "cli"}


@contextmanager
def acting(by: dict[str, str] | None):
    token = _ACTOR.set(clean_actor(by) or _ACTOR.get())
    try:
        yield
    finally:
        _ACTOR.reset(token)


def same_writer(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """One person is one writer whatever window they use; agents are told apart by their name."""
    return a.get("kind") == b.get("kind") and (a.get("kind") != "agent" or a.get("name") == b.get("name"))


def own(step: dict[str, Any], by: dict[str, str]) -> bool:
    """Whether `by` may take this step back with plain Undo. Steps from before names are the person's;
    the command line, which has no name of its own, also answers for changes it merely found."""
    made = step.get("by") or {}
    if made.get("kind") == "earlier":
        return by["kind"] in ("person", "cli")
    if made.get("kind") == "outside":
        return by["kind"] == "cli"
    return same_writer(made, by)


def who(by: dict[str, Any], to: dict[str, Any] | None = None) -> str:
    """The writer's name, as told to `to`."""
    if to is not None and same_writer(by, to):
        return "You"
    kind = by.get("kind")
    if kind == "agent":
        return by.get("name") or "The agent"
    return {"person": "The musician", "cli": "A command", "outside": "Another program"}.get(kind, "An earlier change")


# ---- the parts of a song ----------------------------------------------------

_APART = ("schema_version", "tracks", "returns", "master", "loop")
_GROUPED = ("fx", "automation", "locked", "lock_sha256")


def _same(a: Any, b: Any) -> bool:
    if a is MISSING or b is MISSING:
        return a is b
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _object(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _fx_group(holder: dict) -> Any:
    """A chain and the automation of its stages move together: older tools are automated by their place."""
    group = {}
    if "fx" in holder:
        group["chain"] = holder["fx"]
    automation = _object(holder.get("automation"))
    if "fx" in automation:
        group["lanes"] = automation["fx"]
    return group or MISSING


def _other_automation(holder: dict) -> Any:
    if "automation" not in holder:
        return MISSING
    automation = holder["automation"]
    if not isinstance(automation, dict):
        return automation
    return {key: value for key, value in automation.items() if key != "fx"}


def value_of(song: dict, files: dict, key: tuple) -> Any:
    kind = key[0]
    if kind == "file" or kind == "audio":
        return files.get(key, MISSING)
    if kind == "track":
        _, name, field = key
        track = _object(song.get("tracks")).get(name, MISSING)
        if track is MISSING or field == "":
            return track
        if field == "fx":
            return _fx_group(track)
        if field == "automation":
            return _other_automation(track)
        if field == "lock":
            return {k: track[k] for k in ("locked", "lock_sha256") if k in track} or MISSING
        return track.get(field, MISSING)
    if kind == "return":
        return _object(song.get("returns")).get(key[1], MISSING)
    if kind == "master":
        master = _object(song.get("master"))
        if key[1] == "fx":
            return _fx_group(master)
        if key[1] == "automation":
            return _other_automation(master)
        return master.get(key[1], MISSING)
    if kind == "loop":
        return _object(song.get("loop")).get(key[1], MISSING)
    return song.get(key[1], MISSING)


def _put(holder: dict, key: str, value: Any, previous: str | None = None) -> None:
    """Set or remove one entry; one that comes back goes behind the entry it used to follow."""
    if value is MISSING:
        holder.pop(key, None)
    elif key in holder or previous is None:
        holder[key] = value
    else:
        items = list(holder.items())
        at = next((i + 1 for i, (name, _) in enumerate(items) if name == previous), len(items) if previous else 0)
        items.insert(at, (key, value))
        holder.clear()
        holder.update(items)


def _put_automation(holder: dict, lanes: Any = None, rest: Any = None) -> None:
    now = _object(holder.get("automation"))
    had = "automation" in holder
    fx = now.get("fx", MISSING) if lanes is None else lanes
    other = ({k: v for k, v in now.items() if k != "fx"} if had else MISSING) if rest is None else rest
    if other is MISSING and fx is MISSING:
        holder.pop("automation", None)
        return
    merged = dict(other) if isinstance(other, dict) else {}
    if fx is not MISSING:
        merged["fx"] = fx
    holder["automation"] = merged


def set_value(song: dict, files: dict, key: tuple, value: Any, previous: str | None = None) -> None:
    kind = key[0]
    if kind == "file" or kind == "audio":
        if value is MISSING:
            files.pop(key, None)
        else:
            files[key] = value
        return
    if kind == "track":
        _, name, field = key
        tracks = song.setdefault("tracks", {})
        if field == "":
            _put(tracks, name, value, previous)
            return
        track = tracks.get(name)
        if track is None:
            raise Conflict(key, "removed")
        if field == "fx":
            group = _object(value)
            _put(track, "fx", group.get("chain", MISSING))
            _put_automation(track, lanes=group.get("lanes", MISSING))
        elif field == "automation":
            _put_automation(track, rest=value)
        elif field == "lock":
            for part in ("locked", "lock_sha256"):
                _put(track, part, _object(value).get(part, MISSING))
        else:
            _put(track, field, value)
        return
    if kind == "return":
        _put(song.setdefault("returns", {}), key[1], value, previous)
        return
    if kind == "master":
        master = song.setdefault("master", {})
        if key[1] == "fx":
            group = _object(value)
            _put(master, "fx", group.get("chain", MISSING))
            _put_automation(master, lanes=group.get("lanes", MISSING))
        elif key[1] == "automation":
            _put_automation(master, rest=value)
        else:
            _put(master, key[1], value)
        return
    if kind == "loop":
        _put(song.setdefault("loop", {}), key[1], value)
        return
    _put(song, key[1], value)


def _keys(old: dict, new: dict) -> list[tuple]:
    keys: list[tuple] = []
    every = lambda a, b: list(dict.fromkeys([*a, *b]))
    for name in every(old, new):
        if name not in _APART:
            keys.append(("song", name))
    for name in every(_object(old.get("returns")), _object(new.get("returns"))):
        keys.append(("return", name))
    for name in every(_object(old.get("master")), _object(new.get("master"))):
        if name not in ("fx", "automation"):
            keys.append(("master", name))
    if "master" in old or "master" in new:
        keys += [("master", "fx"), ("master", "automation")]
    for name in every(_object(old.get("loop")), _object(new.get("loop"))):
        keys.append(("loop", name))
    before, after = _object(old.get("tracks")), _object(new.get("tracks"))
    for name in every(before, after):
        if name not in before or name not in after:
            keys.append(("track", name, ""))
            continue
        if before[name] == after[name]:
            continue
        fields = [f for f in every(_object(before[name]), _object(after[name])) if f not in _GROUPED]
        keys += [("track", name, field) for field in [*fields, "fx", "automation", "lock"]]
    return keys


def _previous(song: dict, key: tuple) -> str:
    holder = _object(song.get("tracks" if key[0] == "track" else "returns"))
    names = list(holder)
    name = key[1]
    return names[names.index(name) - 1] if name in names and names.index(name) else ""


def diff(old_song: dict, old_files: dict, new_song: dict, new_files: dict) -> list[dict[str, Any]]:
    """The parts that differ. Files are {("file"|"audio", path): content hash}."""
    parts = []
    for key in _keys(old_song, new_song):
        before, after = value_of(old_song, old_files, key), value_of(new_song, new_files, key)
        if _same(before, after):
            continue
        part: dict[str, Any] = {"key": key, "before": before, "after": after}
        whole = (key[0] == "track" and key[2] == "") or key[0] == "return"
        if whole and after is MISSING:
            part["follows"] = _previous(old_song, key)
        if key[0] == "track" and key[2] == "" and before is MISSING:
            # What the track plays as added: notes written to it later are somebody's work.
            source = str(_object(after).get("source") or "")
            if ("file", source) in new_files:
                part["plays"] = {source: new_files[("file", source)]}
        parts.append(part)
    for key in dict.fromkeys([*old_files, *new_files]):
        before, after = old_files.get(key, MISSING), new_files.get(key, MISSING)
        if before != after:
            parts.append({"key": key, "before": before, "after": after})
    return parts


# ---- taking changes back ------------------------------------------------------

_WHAT_IT_IS = ("type", "fx", "kind", "source", "plugin")


def _ided(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, dict) and "id" in item for item in value)


def _merge_list(key: tuple, after: list, before: list, now: list, identity) -> list:
    """Items by identity. Others' order wins unless this step is what moved them; an item that comes back
    goes behind the one it used to follow, and if that one is gone nobody can say where it belongs."""
    names = [[identity(item) for item in value] for value in (after, before, now)]
    if any(len(set(found)) != len(found) for found in names):
        raise Conflict(key)
    a, b, n = ({identity(item): item for item in value} for value in (after, before, now))
    out = _merge(key, a, b, n)
    shared = [i for i in n if i in a and i in b]
    was, is_now, has = ([i for i in value if i in shared] for value in (a, b, n))
    order = list(n)
    if was != is_now:
        if has != was:
            raise Conflict(key, "order")
        replacement = iter(is_now)
        order = [next(replacement) if i in shared else i for i in order]
    before_order = list(b)
    for at, item in enumerate(before_order):
        if item not in out or item in order:
            continue
        if order and at and before_order[at - 1] not in order:
            raise Conflict(key, "order")
        if order and not at and len(before_order) > 1 and before_order[1] not in order:
            raise Conflict(key, "order")
        order.insert(order.index(before_order[at - 1]) + 1 if at and before_order[at - 1] in order else 0, item)
    return [out[i] for i in order if i in out]


def _merge(key: tuple, after: Any, before: Any, now: Any) -> Any:
    """`now` with the change from `after` back to `before`; what was changed since stays."""
    if _same(after, before):
        return now
    if _same(now, after):
        return copy.deepcopy(before)
    if _same(now, before):
        return now
    if isinstance(after, dict) and isinstance(before, dict) and isinstance(now, dict):
        for name in _WHAT_IT_IS + (("name",) if key[-1:] == ("engine",) else ()):
            if name in after and name in now and not _same(after[name], now[name]):
                raise Conflict(key)
        out = dict(now)
        order = list(dict.fromkeys([*before, *after]))
        for name in order:
            join = _merge_machines if name == "machines" else _merge
            merged = join(key, after.get(name, MISSING), before.get(name, MISSING), now.get(name, MISSING))
            names = list(before)
            previous = names[names.index(name) - 1] if name in names and names.index(name) else ""
            _put(out, name, merged, previous)
        return out
    values = (after, before, now)
    if all(_ided(value) for value in values):
        return _merge_list(key, after, before, now, lambda item: str(item["id"]))
    raise Conflict(key)


def _stage(item: Any) -> str:
    item = _object(item)
    return json.dumps([item.get("fx"), item.get("id") or item.get("plugin")])


def _merge_machines(key: tuple, after: Any, before: Any, now: Any) -> Any:
    """The records beside a chain, matched by id; no records and an empty list are the same."""
    merged = _merge(key, *([] if value is MISSING else value for value in (after, before, now)))
    return merged if merged is MISSING else merged or MISSING


def _merge_fx(key: tuple, after: Any, before: Any, now: Any) -> Any:
    if _same(after, before):
        return now
    if _same(now, after):
        return copy.deepcopy(before)
    if _same(now, before):
        return now
    groups = [_object(value) for value in (after, before, now)]
    chains = [group.get("chain") if isinstance(group.get("chain"), list) else [] for group in groups]
    lanes = [group.get("lanes") if isinstance(group.get("lanes"), list) else [] for group in groups]
    names = [[_stage(item) for item in chain] for chain in chains]
    moved = not names[0] == names[1] == names[2]
    # A lane that names no tool follows a place in the chain, which others may since have changed.
    by_place = any("tool" not in lane for found in lanes for lane in found if isinstance(lane, dict))
    if by_place and names[2] != names[0]:
        raise Conflict(key, "order")
    if any(len(set(found)) != len(found) for found in names):
        # Two of one effect without ids can only be told apart by place.
        if moved:
            raise Conflict(key, "order")
        chain = [_merge(key, a, b, n) for a, b, n in zip(*chains)]
    else:
        chain = _merge_list(key, chains[0], chains[1], chains[2], _stage)
    lane = lambda item: json.dumps([_object(item).get("tool"), _object(item).get("stage") if _object(item).get("tool") is None else None, _object(item).get("param")])
    merged_lanes = _merge_list(key, lanes[0], lanes[1], lanes[2], lane) if any(lanes) else []
    # A tool that moved takes its lanes to its new place.
    places = {_object(item).get("id"): i for i, item in enumerate(chain) if _object(item).get("id")}
    merged_lanes = [dict(item, stage=places[item["tool"]]) if item.get("tool") in places else item for item in merged_lanes]
    out = {}
    if chain or "chain" in groups[1]:
        out["chain"] = chain
    if merged_lanes or "lanes" in groups[1]:
        out["lanes"] = merged_lanes
    return out or MISSING


def take_back(song: dict, files: dict, parts: list[dict], merge_notes) -> None:
    """Reverse one step's parts in `song` and `files`, in place. Raises Conflict and leaves them partly
    changed, so the caller works on copies. merge_notes(base, mine, theirs) combines note files by hash."""
    for part in parts:
        key, before, after = tuple(part["key"]), part["before"], part["after"]
        now = value_of(song, files, key)
        if key[0] == "file":
            if now == after:
                merged = before
            elif now == before:
                merged = now
            elif MISSING in (now, before, after):
                raise Conflict(key)
            else:
                merged = merge_notes(key, after, before, now)
        elif key[0] == "audio":
            if now != after and now != before:
                raise Conflict(key)
            merged = before if now == after else now
        elif key[0] in ("track", "master") and key[-1] == "fx":
            merged = _merge_fx(key, after, before, now)
        else:
            if key[0] == "track" and key[2] == "" and before is MISSING and now is not MISSING:
                for source, sha in (part.get("plays") or {}).items():
                    if files.get(("file", source)) not in (None, sha):
                        raise Conflict(("file", source))
            join = _merge_machines if key[-1] == "machines" else _merge
            merged = join(key, after, before, now)
        if merged is not now:
            set_value(song, files, key, merged, part.get("follows"))


def check(song: dict, changed: list[tuple], exists) -> None:
    """Refuse a result that points at something that is gone, or that changes a locked track."""
    tracks, returns = _object(song.get("tracks")), _object(song.get("returns"))
    for name, track in tracks.items():
        for bus in _object(track.get("sends")):
            if bus not in returns:
                raise Conflict(("return", bus), f"{name} sends to it")
        for source in (track.get("source"), *(clip.get("source") for clip in track.get("clips") or [])):
            if source and any(key[0] in ("track", "file", "audio") and (key[1] == name or key[1] == source) for key in changed) \
                    and not exists(source):
                raise Conflict(("track", name, "source"), "its file is gone")
    last = None
    for section in sorted((item for item in song.get("sections") or [] if isinstance(item, dict)),
                          key=lambda item: float(item.get("start_bar") or 0)):
        if last is not None and ("song", "sections") in changed \
                and float(section.get("start_bar") or 0) < float(last.get("end_bar") or 0):
            raise Conflict(("song", "sections"), "they would overlap")
        last = section
    keys = [_object(item).get("key") for chain in
            [*(t.get("fx") for t in tracks.values()), *(_object(b).get("chain") for b in returns.values()),
             _object(song.get("master")).get("fx")] if isinstance(chain, list) for item in chain]
    for source in [*keys, _object(_object(song.get("master")).get("sidechain")).get("source")]:
        if isinstance(source, str) and source and source not in tracks and any(
                key[0] == "track" and key[1] == source for key in changed):
            raise Conflict(("track", source, ""), "a tool listens to it")


# ---- the words -----------------------------------------------------------------

_FIELDS = {"gain_db": "level", "pan": "pan", "mute": "mute", "solo": "solo", "lock": "lock", "engine": "instrument",
           "fx": "tools", "sends": "sends", "automation": "automation", "clips": "clips", "source": "sound file",
           "takes": "takes"}


def what(key: tuple, song: dict) -> tuple[str, str]:
    """A part in words, long and short: ("the level of bass", "the level")."""
    kind = key[0]
    if kind == "track":
        _, name, field = key
        if not field:
            return name, "it"
        label = _FIELDS.get(field, field.replace("_", " "))
        return f"the {label} of {name}", f"the {label}"
    if kind == "file":
        users = [name for name, track in _object(song.get("tracks")).items() if _object(track).get("source") == key[1]]
        return f"the notes of {users[0] if users else Path(key[1]).stem}", "the notes"
    if kind == "audio":
        return f"the recording {Path(key[1]).name}", "the recording"
    if kind == "return":
        return f"the return '{key[1]}'", "the return"
    if kind == "master":
        label = {"fx": "tools on the master", "automation": "automation of the master"}.get(key[1])
        return (f"the {label}" if label else f"the master's {key[1].replace('_', ' ')}"), "it"
    if kind == "loop":
        return "the loop", "the loop"
    label = {"bpm": "tempo", "bars": "length", "key": "key", "sections": "sections"}.get(key[1], key[1].replace("_", " "))
    return f"the {label}", f"the {label}"


def label_of(parts: list[dict], song: dict) -> str:
    """A step's name when its edit gave none."""
    found = []
    for part in parts:
        key = tuple(part["key"])
        if key[0] == "track" and key[2] == "":
            found.append(("Added " if part["before"] is MISSING else "Removed ") + key[1])
        else:
            found.append(what(key, song)[0])
    found = list(dict.fromkeys(found))
    text = ", ".join(found[:3]) + (f" and {len(found) - 3} more" if len(found) > 3 else "")
    return text[:1].upper() + text[1:] if text else "A save that changed nothing"


def _touching(key: tuple, other: tuple) -> bool:
    if key == other:
        return True
    if key[0] == "track" and other[0] == "track" and key[1] == other[1]:
        return "" in (key[2], other[2])
    return False


def refusal(conflict: Conflict, lines: list[dict], step: dict, song: dict, by: dict) -> str:
    """Who changed what since the step, in one sentence."""
    key = conflict.key
    long, short = what(key, song)
    changer = next((line for line in reversed(lines) if line["n"] > step["n"] and line.get("kind") != "drop"
                    and any(_touching(key, tuple(part["key"])) for part in line.get("parts") or [])), None)
    name = who(changer.get("by") or {}, by) if changer else "Something else"
    if conflict.reason == "locked":
        return f"{key[1]} is locked, so nothing was changed. Unlock it first."
    if conflict.reason not in ("changed", "order", "removed"):
        return f"Nothing was changed: {long} cannot go back, because {conflict.reason}."
    if conflict.reason == "removed":
        return f"{name} removed {key[1]} after that step, so nothing was changed. Bring the track back first."
    return f"{name} changed {long} after that step, so nothing was changed. Take that change back first, or set {short} yourself."


# ---- which step is next ----------------------------------------------------------

def cancelled(lines: list[dict]) -> set[int]:
    """The numbers of the steps a standing later step takes back."""
    gone: set[int] = set()
    for line in reversed(lines):
        if line["n"] not in gone or line.get("kind") == "drop":
            gone.update(line.get("targets") or [])
    return gone


def undoable(lines: list[dict], by: dict) -> list[dict]:
    """The writer's standing changes, oldest first. Plain Undo takes the last."""
    gone = cancelled(lines)
    return [line for line in lines if line.get("kind") in ("edit", "revert") and line["n"] not in gone and own(line, by)]


def redoable(lines: list[dict], by: dict) -> list[dict]:
    """The writer's undos since its last change, newest last."""
    gone = cancelled(lines)
    changed = max((line["n"] for line in lines if line.get("kind") in ("edit", "revert") and own(line, by)), default=0)
    return [line for line in lines if line.get("kind") == "undo" and line["n"] not in gone
            and line["n"] > changed and own(line, by)]


# ---- the log ----------------------------------------------------------------------

def _blob(root: Path, data: bytes) -> str:
    sha = hashlib.sha256(data).hexdigest()
    path = root / BLOBS / sha
    if not path.is_file() or path.stat().st_size != len(data):
        safe_save.replace(path, data)
    return sha


def read_blob(root: Path, sha: str) -> bytes:
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise Damaged("Invalid history hash")
    try:
        data = (root / BLOBS / sha).read_bytes()
    except FileNotFoundError:
        raise Damaged(f"History file missing: {sha}") from None
    if hashlib.sha256(data).hexdigest() != sha:
        raise Damaged(f"History file damaged: {sha}")
    return data


def _encode(root: Path, value: Any) -> Any:
    if value is MISSING:
        return {"$paw": "missing"}
    text = json.dumps(value)
    if len(text) <= _INLINE:
        return value
    return {"$paw": "blob", "sha": _blob(root, text.encode("utf-8"))}


def decode(root: Path, value: Any) -> Any:
    if isinstance(value, dict) and value.get("$paw") == "missing":
        return MISSING
    if isinstance(value, dict) and value.get("$paw") == "blob":
        return json.loads(read_blob(root, value.get("sha")))
    return value


def parts_of(root: Path, line: dict) -> list[dict]:
    """A step's parts with their values read back."""
    return [{**part, "key": tuple(part["key"]), "before": decode(root, part["before"]),
             "after": decode(root, part["after"])} for part in line.get("parts") or []]


def _line(raw: bytes) -> dict | None:
    try:
        line = json.loads(raw)
    except ValueError:
        return None
    if isinstance(line, dict) and isinstance(line.get("n"), int) and isinstance(line.get("kind"), str):
        return line
    return None


def load(root: Path) -> list[dict]:
    """Every whole step. A line cut off by a power cut, or damaged, is left out; the others count."""
    try:
        raw = (root / LOG).read_bytes()
    except FileNotFoundError:
        return []
    whole = raw.split(b"\n")[:-1]
    return [line for line in (_line(item) for item in whole if item) if line]


def last(root: Path) -> dict | None:
    """The newest whole step, without reading the whole log."""
    try:
        with (root / LOG).open("rb") as file:
            size = file.seek(0, os.SEEK_END)
            span = 1 << 14
            while True:
                file.seek(max(0, size - span))
                pieces = file.read().split(b"\n")[:-1]
                if span < size:
                    pieces = pieces[1:]  # the first may be half a line
                for item in reversed(pieces):
                    found = _line(item) if item else None
                    if found:
                        return found
                if span >= size:
                    return None
                span *= 8
    except FileNotFoundError:
        return None


def step(root: Path, n: int, kind: str, by: dict, label: str, parts: list[dict], targets=None, song=None,
         to: str = "") -> dict:
    """One line of the log, its large values already on the drive."""
    line = {"n": n, "id": uuid4().hex[:16], "at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "kind": kind, "by": by, "label": label, "song": song or [None, None], "to": to,
            "parts": [{**part, "key": list(part["key"]), "before": _encode(root, part["before"]),
                       "after": _encode(root, part["after"])} for part in parts]}
    if targets:
        line["targets"] = list(targets)
    return line


def append(root: Path, lines: list[dict]) -> None:
    path = root / LOG
    data = b"".join(json.dumps(line, separators=(",", ":")).encode("utf-8") + b"\n" for line in lines)
    safe_save.make_folders(path.parent)
    new = not path.is_file()
    with path.open("ab+") as file:
        size = file.seek(0, os.SEEK_END)
        if size:
            file.seek(size - 1)
            if file.read(1) != b"\n":
                data = b"\n" + data  # a cut-off line stays its own, unread
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    if new:
        safe_save.sync_folder(path.parent)


def keep(root: Path, lines: list[dict]) -> None:
    """Replace the log, for steps that never took place."""
    data = b"".join(json.dumps(line, separators=(",", ":")).encode("utf-8") + b"\n" for line in lines)
    safe_save.replace(root / LOG, data)
