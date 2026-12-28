"""Three-way merging of note files, shared by saving from the piano roll and by Undo.

A MIDI file is compared as the events it holds, in exact beats (ticks over ticks per beat): what one side
removed and added is applied to the other side's file, unless both changed the same notes.
"""

from __future__ import annotations

import os
from collections import Counter
from fractions import Fraction
from pathlib import Path

import midi_ops


class Overlap(Exception):
    """Both sides changed the same notes or controller values. `events` names some of them."""

    def __init__(self, message: str, events=()):
        super().__init__(message)
        self.message, self.events = message, list(events)


class Timing(Exception):
    """The two files use timings that one file cannot hold."""


def read_doc(data: bytes, folder: Path) -> dict:
    tmp = folder / f".merge.{os.urandom(4).hex()}.mid"
    try:
        tmp.write_bytes(data)
        return midi_ops.to_json_dict(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def midi_events(doc: dict) -> Counter:
    """Every note, controller and pitch-bend event of a MIDI file, in exact beats."""
    tpb = int(doc["ticks_per_beat"])
    tick = lambda beat: Fraction(round(beat * tpb), tpb)
    events: Counter = Counter()
    for n in doc.get("notes") or []:
        start = tick(n["start_beat"])
        events[("note", int(n["channel"]), int(n["track"]), int(n["pitch"]), start, tick(n["start_beat"] + n["dur_beat"]), int(n["velocity"]))] += 1
    for c in doc.get("cc") or []:
        events[("cc", int(c["ch"]), int(c["track"]), int(c["control"]), tick(c["beat"]), int(c["value"]))] += 1
    for w in doc.get("wheel") or []:
        events[("wheel", int(w["ch"]), int(w["track"]), 0, tick(w["beat"]), int(w["pitch"]))] += 1
    return events


def _touches(ours: Counter, theirs: Counter) -> list:
    """Changed events of one side that touch a changed event of the other: the same note sounding at an
    overlapping time on the same pitch, channel and part, or a change inside the span of the other
    side's changes on the same controller or pitch-bend lane."""
    lanes: dict = {}
    for event in theirs:
        lanes.setdefault(event[:4], []).append(event)
    hits = []
    for event in ours:
        others = lanes.get(event[:4]) or []
        if event[0] == "note":
            if any(event[4] < other[5] and other[4] < event[5] for other in others):
                hits.append(event)
        elif others:
            mine = [e[4] for e in ours if e[:4] == event[:4]]
            span = [e[4] for e in others]
            if min(mine) <= max(span) and min(span) <= max(mine):
                hits.append(event)
    return hits


def merge_events(base: Counter, mine: Counter, theirs: Counter) -> Counter | None:
    """Theirs with the changes from base to mine. None when there is nothing to change."""
    removed_m, added_m = base - mine, mine - base
    removed_t, added_t = base - theirs, theirs - base
    if not removed_m and not added_m:
        return None
    if removed_m == removed_t and added_m == added_t and all(base[e] == 1 for e in removed_m) and all(theirs[e] == 1 for e in added_m):
        return None
    hits = _touches(removed_m + added_m, removed_t + added_t)
    if hits:
        raise Overlap("This edit and a newer saved change touch the same notes. Nothing was saved; review both versions.", hits)
    result = theirs.copy()
    result.subtract(removed_m)
    if any(count < 0 for count in result.values()):
        raise Overlap("This edit removes notes the saved version no longer has. Nothing was saved; review both versions.")
    result = +result
    result.update(added_m)
    return result


def control_order(doc: dict) -> dict:
    """Controller and pitch-bend values per lane and exact beat, in file order: the last one at a beat wins."""
    tpb = int(doc["ticks_per_beat"])
    order: dict = {}
    for kind, rows, key, value in (("cc", doc.get("cc") or [], "control", "value"), ("wheel", doc.get("wheel") or [], None, "pitch")):
        for row in rows:
            lane = (kind, int(row["ch"]), int(row["track"]), int(row[key]) if key else 0, Fraction(round(row["beat"] * tpb), tpb))
            order.setdefault(lane, []).append(int(row[value]))
    return order


def merge_control_order(base: dict, mine: dict, theirs: dict) -> dict:
    """Each lane and beat keeps the value order of the side that changed it there, or the saved order."""
    merged = {}
    for at in set(base) | set(mine) | set(theirs):
        was, ours, saved = base.get(at, []), mine.get(at, []), theirs.get(at, [])
        if ours != was and saved != was and ours != saved:
            raise Overlap("This edit and a newer saved change touch the same controller values. Nothing was saved; review both versions.", [at + (0,)])
        merged[at] = ours if ours != was else saved
    return {at: values for at, values in merged.items() if values}


def merged_payload(events: Counter, tpbs: list[int], keep: dict, order: dict) -> dict:
    times = [e[4] for e in events] + [e[5] for e in events if e[0] == "note"]
    for tpb in tpbs:
        if 24 <= tpb <= 9600 and all((t * tpb).denominator == 1 for t in times):
            break
    else:
        raise Timing("The two versions use timings that cannot be written together. Nothing was saved.")
    notes, cc, wheel = [], [], []
    for event, count in sorted(events.items()):
        kind, ch, part, key, at = event[:5]
        for _ in range(count):
            if kind == "note":
                notes.append({"beat": float(at), "dur": float(event[5] - at), "pitch": key, "vel": event[6], "ch": ch, "track": part})
    for (kind, ch, part, key, at), values in sorted(order.items()):
        for value in values:
            if kind == "cc":
                cc.append({"beat": float(at), "ch": ch, "track": part, "control": key, "value": value})
            else:
                wheel.append({"beat": float(at), "ch": ch, "track": part, "pitch": value})
    return {**keep, "ticks_per_beat": tpb, "notes": notes, "cc": cc, "wheel": wheel}


def merge_files(base: bytes, mine: bytes, theirs: bytes, folder: Path) -> bytes:
    """The note file `theirs` with the changes from `base` to `mine`."""
    base_doc, mine_doc, theirs_doc = (read_doc(data, folder) for data in (base, mine, theirs))
    order = merge_control_order(control_order(base_doc), control_order(mine_doc), control_order(theirs_doc))
    result = merge_events(midi_events(base_doc), midi_events(mine_doc), midi_events(theirs_doc))
    if result is None:
        if order == control_order(theirs_doc):
            return theirs
        result = midi_events(theirs_doc)
    keep = {"bpm": theirs_doc["bpm"], "time_signature": theirs_doc["time_signature"], "unit": "beats", "programs": theirs_doc["programs"]}
    payload = merged_payload(result, [int(theirs_doc["ticks_per_beat"]), int(mine_doc["ticks_per_beat"])], keep, order)
    tmp = folder / f".merge.{os.urandom(4).hex()}.mid"
    try:
        midi_ops.from_json(payload, tmp, bpm=float(payload["bpm"]), tpb=payload["ticks_per_beat"])
        readback = midi_ops.to_json_dict(tmp)
        if midi_events(readback) != result or control_order(readback) != order:
            raise Overlap("The combined notes did not read back exactly. Nothing was saved.")
        return tmp.read_bytes()
    finally:
        tmp.unlink(missing_ok=True)
