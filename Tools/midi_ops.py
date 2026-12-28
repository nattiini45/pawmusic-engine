"""Surgical MIDI inspection, transformation, validation, and ABC-to-MIDI tools."""

from __future__ import annotations

import argparse
import bisect
import io
import json
import math
import os
import re
import stat
import sys
from dataclasses import dataclass, asdict, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import mido
import numpy as np
import project
import safe_save

NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

INSTRUMENT_RANGES: dict[str, tuple[int, int]] = {
    "generic": (0, 127),
    "Cedar": (40, 88),
    "Willow": (60, 96),
    "Pipit": (60, 96),
    "Lark": (60, 96),
    "Breaker": (37, 84),
    "Axle": (21, 69),
    "Walnut": (28, 67),
    "Maple": (28, 96),
    "Flint": (51, 85),
    "Copper": (40, 88),
}


def midi_note_name(pitch: int) -> str:
    return f"{NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


@dataclass
class Note:
    start_beat: float
    dur_beat: float
    pitch: int
    velocity: int
    channel: int = 0
    track: int = 0


@dataclass
class ControlEvent:
    beat: float
    kind: str  # "control_change" | "pitchwheel" | "program_change"
    channel: int
    track: int = 0
    control: int | None = None
    value: int | None = None
    pitch: int | None = None
    program: int | None = None


@dataclass
class MidiDocument:
    ticks_per_beat: int
    bpm: float
    time_signature: tuple[int, int]
    notes: list[Note]
    controls: list[ControlEvent]
    hanging_notes: int = 0
    # (beat, tempo in microseconds per beat) for every set_tempo in the source file.
    tempo_map: list[tuple[float, int]] = field(default_factory=list)


def _guard_lock(song_dir: Path | None, track_id: str | None) -> None:
    if song_dir is not None and track_id is not None:
        project.assert_unlocked(song_dir, track_id)


def guard_output(path: Path) -> None:
    """Check every owner, including aliases and CLI writes without --track."""
    target = Path(path).resolve()
    for root in target.parents:
        if not (root / "song.json").is_file():
            continue
        for tid, track in project.load_song(root).get("tracks", {}).items():
            if track.get("locked"):
                source = project.resolve_song_asset(root, track["source"])
                if source == target or (target.exists() and source.exists() and source.samefile(target)):
                    project.assert_unlocked(root, tid)


def parse_time_sig(spec: str) -> tuple[int, int]:
    num_s, den_s = spec.strip().split("/", 1)
    num, den = int(num_s), int(den_s)
    if num <= 0 or den <= 0:
        raise ValueError(f"Invalid time signature: {spec}")
    return (num, den)


def beats_per_bar(time_signature: tuple[int, int]) -> float:
    num, den = time_signature
    return float(num) * (4.0 / float(den))


def tempo_warning(
    doc: MidiDocument, time_signature: tuple[int, int] | None = None, bar_starts: list[float] | None = None
) -> str | None:
    """What to say about a file whose tempo changes: a song plays at one tempo."""
    at_beat = dict(sorted(doc.tempo_map, key=lambda event: event[0]))  # the last one on a beat wins
    bpm = round(mido.tempo2bpm(at_beat.pop(0.0, 500000)), 2)
    changes: list[tuple[float, float, float]] = []
    for beat, tempo in at_beat.items():
        new = round(mido.tempo2bpm(tempo), 2)
        if new != bpm:
            changes.append((beat, bpm, new))
            bpm = new
    if not changes:
        return None
    beat, before, after = changes[0]
    if bar_starts:
        bar = max(1, bisect.bisect_right(bar_starts, beat + 1e-9))
    else:
        bar = int((beat + 1e-9) // beats_per_bar(time_signature or doc.time_signature)) + 1
    more = f", the first of {len(changes)} changes" if len(changes) > 1 else ""
    return (
        f"Tempo changes in this MIDI file are not played: it goes from {before:g} to {after:g} bpm at bar {bar}{more}. "
        "PawMusic plays a song at one tempo."
    )


def read_midi(path: Path) -> MidiDocument:
    return _read_events(_open_midi(path))


def _read_events(mid: mido.MidiFile) -> MidiDocument:
    tpb = mid.ticks_per_beat or 480
    bpm = 120.0
    ts = (4, 4)
    notes: list[Note] = []
    controls: list[ControlEvent] = []
    tempo_events: list[tuple[float, int]] = []
    hanging = 0

    for t_idx, track in enumerate(mid.tracks):
        tick = 0
        active: dict[tuple[int, int], list[tuple[float, int]]] = {}
        for msg in track:
            tick += msg.time
            beat = tick / tpb
            if msg.is_meta:
                if msg.type == "set_tempo":
                    tempo_events.append((beat, int(msg.tempo)))
                elif msg.type == "time_signature" and tick == 0:
                    ts = (int(msg.numerator), int(msg.denominator))
                continue
            if msg.type == "note_on" and msg.velocity > 0:
                active.setdefault((msg.channel, msg.note), []).append((beat, msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                q = active.get((msg.channel, msg.note))
                if q:
                    s_beat, vel = q.pop(0)
                    dur = max(1.0 / tpb, beat - s_beat)
                    notes.append(
                        Note(
                            start_beat=s_beat,
                            dur_beat=dur,
                            pitch=int(msg.note),
                            velocity=int(vel),
                            channel=int(msg.channel),
                            track=t_idx,
                        )
                    )
            elif msg.type == "control_change":
                controls.append(
                    ControlEvent(
                        beat=beat,
                        kind="control_change",
                        channel=int(msg.channel),
                        track=t_idx,
                        control=int(msg.control),
                        value=int(msg.value),
                    )
                )
            elif msg.type == "pitchwheel":
                controls.append(
                    ControlEvent(
                        beat=beat,
                        kind="pitchwheel",
                        channel=int(msg.channel),
                        track=t_idx,
                        pitch=int(msg.pitch),
                    )
                )
            elif msg.type == "program_change":
                controls.append(
                    ControlEvent(
                        beat=beat,
                        kind="program_change",
                        channel=int(msg.channel),
                        track=t_idx,
                        program=int(msg.program),
                    )
                )
        for (_ch, _pitch), q in active.items():
            hanging += len(q)
            for s_beat, vel in q:
                notes.append(
                    Note(
                        start_beat=s_beat,
                        dur_beat=0.25,
                        pitch=int(_pitch),
                        velocity=int(vel),
                        channel=int(_ch),
                        track=t_idx,
                    )
                )

    notes.sort(key=lambda n: (n.start_beat, n.channel, n.pitch))
    controls.sort(key=lambda c: (c.beat, c.channel))
    tempo_map: list[tuple[float, int]] = []
    for beat, tempo in sorted(tempo_events, key=lambda item: item[0]):
        if beat == 0:
            bpm = round(float(mido.tempo2bpm(tempo)), 4)
        if not tempo_map or tempo_map[-1] != (beat, tempo):
            tempo_map.append((beat, tempo))
    return MidiDocument(
        ticks_per_beat=tpb,
        bpm=bpm,
        time_signature=ts,
        notes=notes,
        controls=controls,
        hanging_notes=hanging,
        tempo_map=tempo_map,
    )


def _checked_tempo(tempo: int) -> int:
    """MIDI stores tempo in microseconds per beat; 0 or more than 24 bits cannot be read back."""
    value = int(tempo)
    if not 1 <= value <= 16777215:
        raise ValueError(f"tempo must be in 1..16777215 microseconds per beat, got {value}")
    return value


def _tempo_from_bpm(bpm: float) -> int:
    if not bpm > 0:
        raise ValueError(f"bpm must be a positive number, got {bpm}")
    return _checked_tempo(mido.bpm2tempo(bpm))


_REPLACE_MESSAGE = {
    "open": "the file is open in another program. Close it and try again; "
            "the previous file was left untouched.",
    "read-only": "the file is read-only. Clear the read-only attribute and try again; "
                 "the previous file was left untouched.",
    "permission": "you do not have permission to write this file. Check the file permissions "
                  "and try again; the previous file was left untouched.",
    "directory": "the target is a directory, not a file. Choose a file path; nothing was changed.",
    "unknown": "the file could not be replaced; the previous file was left untouched.",
}


def _windows_access(target: Path) -> str | None:
    """Ask Windows whether writing is blocked by another handle or by rights.

    os.access on Windows reads the file attributes and ignores the DACL, so a deny ACE
    looks exactly like an open handle. Opening the target for writing tells the two apart:
    ERROR_SHARING_VIOLATION means another program holds it, ERROR_ACCESS_DENIED means the
    rights are missing. Returns None when the question cannot be answered.
    """
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.CreateFileW(
            str(target), 0x40000000,  # GENERIC_WRITE
            0x00000001 | 0x00000002 | 0x00000004,
            None, 3, 0x02000000, None,
        )
    except (ImportError, OSError, AttributeError, ValueError):
        return None
    if handle in (None, 0, -1, 0xFFFFFFFFFFFFFFFF):
        code = ctypes.get_last_error()
        if code == 32:  # ERROR_SHARING_VIOLATION
            return "open"
        if code == 5:  # ERROR_ACCESS_DENIED
            return "permission"
        return None
    kernel32.CloseHandle(handle)
    return "open"


def _replace_blocker(target: Path) -> str:
    """Why target could not be written: directory, read-only, permission, open or unknown."""
    try:
        info = os.stat(target)
    except OSError:
        return "unknown"
    if stat.S_ISDIR(info.st_mode):
        return "directory"
    if getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_READONLY", 0):
        return "read-only"
    write_bits = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    if not info.st_mode & write_bits:
        return "read-only"
    if not os.access(target, os.W_OK):
        return "permission"
    return _windows_access(target) or "open"


def refuse_unwritable(target: Path, existing: os.stat_result) -> None:
    """Swapping a new file in gets around the permissions that writing in place respects, so ask first."""
    if stat.S_ISDIR(existing.st_mode):
        raise PermissionError(f"Cannot replace {target}: {_REPLACE_MESSAGE['directory']}")
    readonly_attribute = getattr(existing, "st_file_attributes", 0) & getattr(
        stat, "FILE_ATTRIBUTE_READONLY", 0
    )
    write_bits = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    if readonly_attribute or not existing.st_mode & write_bits:
        raise PermissionError(f"Cannot replace {target}: {_REPLACE_MESSAGE['read-only']}")
    try:
        os.close(os.open(target, os.O_WRONLY))
    except PermissionError:
        # Windows says the same of a file another program holds, which the write itself reports.
        if _windows_access(target) == "open":
            return
        raise PermissionError(f"Cannot replace {target}: {_REPLACE_MESSAGE['permission']}") from None


def write_midi(doc: MidiDocument, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tpb = int(doc.ticks_per_beat or 960)
    track_ids = sorted({n.track for n in doc.notes} | {c.track for c in doc.controls} | {0})
    mid_type = 1 if len(track_ids) > 1 else 0
    mid = mido.MidiFile(type=mid_type, ticks_per_beat=tpb)

    for idx, tid in enumerate(track_ids):
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        raw_events: list[tuple[int, int, mido.Message]] = []
        if idx == 0:
            # A song with tempo changes must keep them, otherwise every rewrite
            # silently retimes it.
            if doc.tempo_map:
                for beat, tempo in doc.tempo_map:
                    raw_events.append(
                        (
                            max(0, int(round(beat * tpb))),
                            0,
                            mido.MetaMessage("set_tempo", tempo=_checked_tempo(tempo), time=0),
                        )
                    )
            else:
                raw_events.append(
                    (0, 0, mido.MetaMessage("set_tempo", tempo=_tempo_from_bpm(doc.bpm), time=0))
                )
            raw_events.append(
                (
                    0,
                    1,
                    mido.MetaMessage(
                        "time_signature",
                        numerator=int(doc.time_signature[0]),
                        denominator=int(doc.time_signature[1]),
                        time=0,
                    ),
                )
            )
        for c in doc.controls:
            if c.track != tid:
                continue
            tick = max(0, int(round(c.beat * tpb)))
            if c.kind == "control_change":
                msg = mido.Message(
                    "control_change",
                    channel=int(c.channel),
                    control=int(c.control or 0),
                    value=int(max(0, min(127, c.value or 0))),
                    time=0,
                )
            elif c.kind == "pitchwheel":
                msg = mido.Message(
                    "pitchwheel",
                    channel=int(c.channel),
                    pitch=int(max(-8192, min(8191, c.pitch or 0))),
                    time=0,
                )
            elif c.kind == "program_change":
                msg = mido.Message(
                    "program_change",
                    channel=int(c.channel),
                    program=int(max(0, min(127, c.program or 0))),
                    time=0,
                )
            else:
                continue
            raw_events.append((tick, 2, msg))

        for n in doc.notes:
            if n.track != tid:
                continue
            s_tick = max(0, int(round(n.start_beat * tpb)))
            e_tick = max(s_tick + 1, int(round((n.start_beat + n.dur_beat) * tpb)))
            pitch = int(max(0, min(127, n.pitch)))
            vel = int(max(1, min(127, n.velocity)))
            ch = int(max(0, min(15, n.channel)))
            raw_events.append((s_tick, 4, mido.Message("note_on", channel=ch, note=pitch, velocity=vel, time=0)))
            raw_events.append((e_tick, 3, mido.Message("note_off", channel=ch, note=pitch, velocity=0, time=0)))

        raw_events.sort(key=lambda item: (item[0], item[1]))
        prev = 0
        for tick, _order, msg in raw_events:
            delta = max(0, tick - prev)
            prev = tick
            tr.append(msg.copy(time=delta))
        tr.append(mido.MetaMessage("end_of_track", time=0))

    guard_output(out_path)
    _save_midi(out_path, mid)
    return out_path


def _save_midi(out_path: Path, mid: mido.MidiFile) -> None:
    """Encode the whole file first, so a song that cannot be encoded leaves the old one as it was."""

    def encode() -> bytes:
        encoded = io.BytesIO()
        mid.save(file=encoded)
        return encoded.getvalue()

    _save_file(out_path, encode)


def _save_file(out_path: Path, encode) -> None:
    """Write a MIDI or JSON file from the bytes encode() returns.

    An existing file is written where it is, as the public engine does, so it keeps who may use it; a
    save that is interrupted is undone when the file is next read (safe_save). It is opened before
    encoding, without cutting it off, and written through that handle, so another file put under the
    name meanwhile is left as it is. A name with no file behind it is only ever created.
    """

    def cannot_replace() -> PermissionError:
        return PermissionError(f"Cannot replace {out_path}: {_REPLACE_MESSAGE[_replace_blocker(out_path)]}")

    safe_save.restore(out_path)
    try:
        try:
            kind = os.stat(out_path).st_mode
        except OSError:
            kind = 0  # the open says what is wrong
        # A pipe or device takes the bytes as they come; there is nothing in it to keep.
        access = os.O_WRONLY if kind and not stat.S_ISREG(kind) else os.O_RDWR
        fd = os.open(out_path, access | getattr(os, "O_BINARY", 0))
    except FileNotFoundError:
        # Through a link that leads nowhere yet, the file it names is the one created.
        link = out_path.is_symlink()
        target = Path(os.path.realpath(out_path)) if link else out_path

        def still_named() -> None:
            if link and Path(os.path.realpath(out_path)) != target:
                raise OSError(f"{out_path} was replaced while saving; nothing was written to it")

        data = encode()
        still_named()
        safe_save.create(target, data, still_named)
        return
    except (PermissionError, IsADirectoryError) as exc:
        raise cannot_replace() from exc
    try:
        data = encode()
        opened = os.fstat(fd)
        if stat.S_ISREG(opened.st_mode):
            if not os.path.samestat(os.stat(out_path), opened):
                raise OSError(f"{out_path} was replaced while saving; nothing was written to it")
            safe_save.rewrite(fd, out_path, data)
        else:
            with os.fdopen(fd, "wb", closefd=False) as out:
                out.write(data)
    except PermissionError as exc:
        raise cannot_replace() from exc
    finally:
        os.close(fd)


def _open_midi(path: Path) -> mido.MidiFile:
    safe_save.restore(Path(path))
    return mido.MidiFile(str(path))


# Work bounds for the meter map: the events scanned here, and the bars built from them
# (see _MAX_BAR_GRID). They bound the work of a read, not the number of distinct segments.
_MAX_METER_EVENTS = 50_000


def _meter_changes(mid: mido.MidiFile) -> list[tuple[float, float]]:
    """Every time signature in the file as (beat, beats per bar), earliest first.

    Bounded while it is read, because the scan is the cost that stalls a read long before
    any bar grid is built. Legitimate music stays far below the limit: a meter event on
    every bar of a 50,000-bar piece is roughly 55 hours of 4/4 at 60 bpm.
    """
    tpb = mid.ticks_per_beat or 480
    seen: dict[float, float] = {}
    events = 0
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "time_signature":
                events += 1
                if events > _MAX_METER_EVENTS:
                    raise ValueError(
                        f"Meter map of more than {_MAX_METER_EVENTS} time signature events is above "
                        "the supported limit; check the time signature events in this file"
                    )
                seen[tick / tpb] = beats_per_bar((int(msg.numerator), int(msg.denominator)))
    return sorted(seen.items())


_MAX_BAR_GRID = 100_000


def _bar_starts(meters: list[tuple[float, float]], end_beat: float) -> list[float]:
    """Bar start beats for a file whose meter changes part way through."""
    # Count first and build second: a crafted meter (1/2**24) would otherwise
    # materialise millions of entries and stall every read of the file.
    counts: list[int] = []
    for i, (beat, bpb) in enumerate(meters):
        stop = meters[i + 1][0] if i + 1 < len(meters) else end_beat
        if bpb <= 0 or stop <= beat:
            counts.append(0)
            continue
        span = (stop - beat) / bpb
        if not math.isfinite(span) or span > _MAX_BAR_GRID:
            counts.append(_MAX_BAR_GRID + 1)
            continue
        counts.append(math.ceil(span - 1e-9))
    total = sum(counts)
    if total > _MAX_BAR_GRID:
        raise ValueError(
            f"Bar grid of {total} bars is above the supported limit of {_MAX_BAR_GRID}; "
            "check the time signature events in this file"
        )
    starts: list[float] = []
    for i, (beat, bpb) in enumerate(meters):
        cur = beat
        for _ in range(counts[i]):
            starts.append(cur)
            cur += bpb
    return starts


def inspect_midi(path: Path, bpm_override: float | None = None) -> dict[str, Any]:
    mid = _open_midi(path)
    doc = _read_events(mid)
    bpm = float(bpm_override) if bpm_override else doc.bpm
    bpb = beats_per_bar(doc.time_signature)
    end_beat = max([n.start_beat + n.dur_beat for n in doc.notes], default=0.0)
    # End-of-track deltas can extend past the last note release.
    end_tick = max((sum(msg.time for msg in track) for track in mid.tracks), default=0)
    end_beat = max(end_beat, end_tick / doc.ticks_per_beat)
    meters = _meter_changes(mid)
    if meters and meters[0][0] > 0:
        meters.insert(0, (0.0, 4.0))
    # A bar length written again changes nothing, and must not restart the bar.
    meters = [meter for i, meter in enumerate(meters) if not i or meter[1] != meters[i - 1][1]]
    bar_starts = _bar_starts(meters, end_beat) if len({size for _beat, size in meters}) > 1 else []
    if bar_starts:
        # The last bar counts only as far as the file reaches, in the meter it started in.
        size = meters[bisect.bisect_right(meters, (bar_starts[-1], math.inf)) - 1][1]
        total_bars = len(bar_starts) - 1 + min(1.0, (end_beat - bar_starts[-1]) / size)
    else:
        total_bars = end_beat / bpb if bpb else 0.0
    if bpm_override or mid.type == 2 or doc.hanging_notes:
        seconds = end_beat * (60.0 / bpm) if bpm > 0 else 0.0
    else:
        seconds = mid.length
    pitches = [n.pitch for n in doc.notes]
    channels = sorted({n.channel for n in doc.notes})
    pc_hist = {NOTE_NAMES[i]: 0 for i in range(12)}
    per_bar: dict[int, int] = {}
    for n in doc.notes:
        pc_hist[NOTE_NAMES[n.pitch % 12]] += 1
        if bar_starts:
            bar = max(0, bisect.bisect_right(bar_starts, n.start_beat) - 1)
        else:
            bar = int(n.start_beat // bpb) if bpb else 0
        per_bar[bar] = per_bar.get(bar, 0) + 1

    events: list[tuple[float, int]] = []
    for n in doc.notes:
        events.append((n.start_beat, 1))
        events.append((n.start_beat + n.dur_beat, -1))
    events.sort(key=lambda e: (e[0], e[1]))
    cur = 0
    max_poly = 0
    for _t, delta in events:
        cur += delta
        if cur > max_poly:
            max_poly = cur

    cc_nums = sorted({c.control for c in doc.controls if c.kind == "control_change" and c.control is not None})
    has_wheel = any(c.kind == "pitchwheel" for c in doc.controls)
    warning = tempo_warning(doc, bar_starts=bar_starts)
    return {
        **({"warnings": [warning]} if warning else {}),
        "file": str(path),
        "ticks_per_beat": doc.ticks_per_beat,
        "bpm": bpm,
        "time_signature": list(doc.time_signature),
        "total_beats": round(end_beat, 4),
        "total_bars": round(total_bars, 4),
        "seconds": round(seconds, 4),
        "note_count": len(doc.notes),
        "hanging_notes": doc.hanging_notes,
        "channels": channels,
        "pitch_min": min(pitches) if pitches else None,
        "pitch_max": max(pitches) if pitches else None,
        "pitch_min_name": midi_note_name(min(pitches)) if pitches else None,
        "pitch_max_name": midi_note_name(max(pitches)) if pitches else None,
        "max_polyphony": max_poly,
        "pitch_class_histogram": {k: v for k, v in pc_hist.items() if v > 0},
        "notes_per_bar": [per_bar.get(i, 0) for i in range(max(per_bar.keys(), default=-1) + 1)],
        "cc_numbers": cc_nums,
        "has_pitchwheel": has_wheel,
    }


# The file header counts tracks in 16 bits, and one of them is the meta track.
MAX_TRACK = 65534


def _checked(name: str, value: Any, low: int, high: int) -> int:
    """Return an int inside the range, or raise ValueError naming the field."""
    try:
        ivalue = int(value)
        if isinstance(value, bool) or (isinstance(value, float) and value != ivalue):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be an integer, got {value!r}") from None
    if not low <= ivalue <= high:
        raise ValueError(f"{name} must be in {low}..{high}, got {ivalue}")
    return ivalue


def from_json(payload: dict[str, Any], out_path: Path, bpm: float | None = None, tpb: int = 960) -> Path:
    # Validate here rather than clamping on write: the JSON entry point is what the
    # Studio and the remote worker use, and silently rewriting their data is worse
    # than an error that names the field.
    tpb = _checked("ticks_per_beat", payload.get("ticks_per_beat", tpb), 1, 32767)
    try:
        use_bpm = float(bpm or payload.get("bpm", 120.0))
    except (TypeError, ValueError):
        raise ValueError("bpm must be a number") from None
    if not 0 < use_bpm < float("inf"):
        raise ValueError(f"bpm must be a positive number, got {use_bpm}")
    raw_ts = payload.get("time_signature", [4, 4])
    try:
        num = _checked("time_signature numerator", raw_ts[0], 1, 255)
        den = _checked("time_signature denominator", raw_ts[1], 1, 1 << 255)  # a MIDI file stores the exponent
    except (IndexError, KeyError, TypeError):
        raise ValueError(f"time_signature must be [numerator, denominator], got {raw_ts!r}") from None
    if den & (den - 1):
        raise ValueError(f"time_signature denominator must be a power of two, got {den}")
    ts = (num, den)
    unit = payload.get("unit", "beats")
    changes: list[tuple[float, float]] = []
    for entry in [] if bpm else payload.get("tempo_map") or []:
        if isinstance(entry, dict):
            at, entry_bpm = entry.get("beat", 0.0), entry.get("bpm")
        elif isinstance(entry, (list, tuple)) and entry:
            at, entry_bpm = entry[0], (entry[1] if len(entry) > 1 else None)
        else:
            raise ValueError(f"tempo_map entries must be [position, bpm], got {entry!r}")
        if entry_bpm is None:
            raise ValueError(f"tempo_map entry has no bpm: {entry!r}")
        at = float(at)
        if not 0 <= at < float("inf"):
            raise ValueError(f"tempo_map positions must be zero or later, got {at!r}")
        if not 0 < float(entry_bpm) < float("inf"):
            raise ValueError(f"tempo_map bpm must be a positive number, got {entry_bpm!r}")
        changes.append((at, float(entry_bpm)))
    changes.sort(key=lambda item: item[0])  # of two changes on one tick, the later one wins

    # Positions given in seconds become beats at the tempo in force over each stretch.
    marks = [(0.0, 0.0, use_bpm)]
    if unit == "seconds":
        for at, tempo in changes:
            since, beat, rate = marks[-1]
            marks.append((at, beat + (at - since) * rate / 60.0, tempo))

    def to_beat(value: float) -> float:
        if unit != "seconds":
            return value
        since, beat, rate = marks[max(0, bisect.bisect_right(marks, value, key=lambda mark: mark[0]) - 1)]
        return beat + (value - since) * rate / 60.0

    notes: list[Note] = []
    for i, row in enumerate(payload.get("notes", [])):
        if isinstance(row, dict):
            start = float(row.get("beat", row.get("start", row.get("start_beat", 0.0))))
            s = to_beat(start)
            d = to_beat(start + float(row.get("dur", row.get("duration", row.get("dur_beat", 0.5))))) - s
            p = _checked(f"notes[{i}].pitch", row.get("pitch", row.get("note", 60)), 0, 127)
            v = _checked(f"notes[{i}].velocity", row.get("vel", row.get("velocity", 90)), 1, 127)
            ch = _checked(f"notes[{i}].channel", row.get("ch", row.get("channel", 0)), 0, 15)
            tr = _checked(f"notes[{i}].track", row.get("track", 0), 0, MAX_TRACK)
        else:
            s = to_beat(float(row[0]))
            d = to_beat(float(row[0]) + float(row[2])) - s
            p = _checked(f"notes[{i}].pitch", row[1], 0, 127)
            v = _checked(f"notes[{i}].velocity", row[3], 1, 127)
            ch = _checked(f"notes[{i}].channel", row[4], 0, 15) if len(row) > 4 else 0
            tr = _checked(f"notes[{i}].track", row[5], 0, MAX_TRACK) if len(row) > 5 else 0
        notes.append(Note(start_beat=s, dur_beat=max(1.0 / tpb, d), pitch=p, velocity=v, channel=ch, track=tr))

    tempo_map = [(to_beat(at), int(mido.bpm2tempo(tempo))) for at, tempo in changes]
    if tempo_map and all(beat > 0 for beat, _ in tempo_map):
        tempo_map.insert(0, (0.0, _tempo_from_bpm(use_bpm)))

    controls: list[ControlEvent] = []
    for i, c in enumerate(payload.get("cc", [])):
        controls.append(
            ControlEvent(
                beat=to_beat(float(c.get("beat", 0.0))),
                kind="control_change",
                channel=_checked(f"cc[{i}].channel", c.get("ch", c.get("channel", 0)), 0, 15),
                track=_checked(f"cc[{i}].track", c.get("track", 0), 0, MAX_TRACK),
                control=_checked(f"cc[{i}].control", c.get("control"), 0, 127),
                value=_checked(f"cc[{i}].value", c.get("value"), 0, 127),
            )
        )
    for i, pc in enumerate(payload.get("programs", [])):
        controls.append(ControlEvent(
            beat=to_beat(float(pc.get("beat", 0))),
            kind="program_change",
            channel=_checked(f"programs[{i}].channel", pc.get("ch", pc.get("channel", 0)), 0, 15),
            track=_checked(f"programs[{i}].track", pc.get("track", 0), 0, MAX_TRACK),
            program=_checked(f"programs[{i}].program", pc.get("program"), 0, 127),
        ))
    for i, w in enumerate(payload.get("wheel", [])):
        controls.append(
            ControlEvent(
                beat=to_beat(float(w.get("beat", 0.0))),
                kind="pitchwheel",
                channel=_checked(f"wheel[{i}].channel", w.get("ch", w.get("channel", 0)), 0, 15),
                track=_checked(f"wheel[{i}].track", w.get("track", 0), 0, MAX_TRACK),
                pitch=_checked(f"wheel[{i}].pitch", w.get("pitch"), -8192, 8191),
            )
        )

    doc = MidiDocument(
        ticks_per_beat=tpb,
        bpm=use_bpm,
        time_signature=(int(ts[0]), int(ts[1])),
        notes=notes,
        controls=controls,
        tempo_map=tempo_map,
    )
    return write_midi(doc, out_path)


def to_json_dict(path: Path) -> dict[str, Any]:
    doc = read_midi(path)
    return {
        "ticks_per_beat": doc.ticks_per_beat,
        "bpm": doc.bpm,
        "time_signature": list(doc.time_signature),
        "unit": "beats",
        "tempo_map": [[beat, float(mido.tempo2bpm(tempo))] for beat, tempo in doc.tempo_map],
        "notes": [asdict(n) for n in doc.notes],
        "cc": [
            {"beat": c.beat, "ch": c.channel, "track": c.track, "control": c.control, "value": c.value}
            for c in doc.controls
            if c.kind == "control_change"
        ],
        "programs": [
            {"beat": c.beat, "ch": c.channel, "track": c.track, "program": c.program}
            for c in doc.controls
            if c.kind == "program_change"
        ],
        "wheel": [
            {"beat": c.beat, "ch": c.channel, "track": c.track, "pitch": c.pitch}
            for c in doc.controls
            if c.kind == "pitchwheel"
        ],
    }


def transpose_midi(
    in_path: Path,
    out_path: Path,
    semitones: int,
    from_bar: float | None = None,
    to_bar: float | None = None,
    channel: int | None = None,
    include_drums: bool = False,
    beats: tuple[float, float] | None = None,
) -> Path:
    mid = _open_midi(in_path)
    doc = _read_events(mid)
    bpb = beats_per_bar(doc.time_signature)
    start_b = from_bar * bpb if from_bar is not None else -1e9
    end_b = to_bar * bpb if to_bar is not None else 1e9
    if beats is not None:
        start_b, end_b = beats
    # Edit the original events so tempo changes, metadata and trailing silence
    # keep their exact tick positions. Match releases to onsets across bar cuts.
    for track in mid.tracks:
        tick = 0
        active: dict[tuple[int, int], list[int]] = {}
        for msg in track:
            tick += msg.time
            if msg.type not in ("note_on", "note_off"):
                continue
            key = (msg.channel, msg.note)
            if msg.type == "note_on" and msg.velocity:
                if (start_b <= tick / mid.ticks_per_beat < end_b
                        and (channel is None or msg.channel == channel)
                        and (include_drums or msg.channel != 9)):
                    pitch = msg.note + semitones
                    if not 0 <= pitch <= 127:
                        raise ValueError(f"Transposed pitch {pitch} out of MIDI 0..127 bounds")
                    msg.note = pitch
                active.setdefault(key, []).append(msg.note)
            elif active.get(key):
                msg.note = active[key].pop(0)
    guard_output(out_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    _save_midi(Path(out_path), mid)
    return out_path


def _clip_tempo_map(
    tempo_map: list[tuple[float, int]], s_b: float, e_b: float, initial_bpm: float
) -> list[tuple[float, int]]:
    """Keep the tempo in force at the start of a slice plus every change inside it."""
    if not tempo_map:
        return []
    out: list[tuple[float, int]] = []
    carried = (0.0, _tempo_from_bpm(initial_bpm))
    for beat, tempo in sorted(tempo_map, key=lambda item: item[0]):
        if beat < s_b:
            carried = (0.0, tempo)
        elif beat < e_b:
            out.append((beat - s_b, tempo))
    if not out or out[0][0] > 0.0:
        out.insert(0, carried)
    return out


def _copy_control(c: ControlEvent, beat: float) -> ControlEvent:
    return ControlEvent(
        beat=beat,
        kind=c.kind,
        channel=c.channel,
        track=c.track,
        control=c.control,
        value=c.value,
        pitch=c.pitch,
        program=c.program,
    )


def _is_bank_select(c: ControlEvent, channel: int) -> bool:
    return c.kind == "control_change" and c.control in (0, 32) and c.channel == channel


def _order_bank_selects(
    controls: list[ControlEvent], latched: dict[int, list[ControlEvent]]
) -> list[ControlEvent]:
    """A program takes the bank selected before it: send that bank first and a later, pending one after."""
    for channel, bank in latched.items():
        program = next(c for c in controls if c.kind == "program_change" and c.channel == channel)
        group = [c for c in controls if c is program or _is_bank_select(c, channel)]
        wanted = [*bank, program, *(c for c in group if c is not program and c not in bank)]
        if wanted != group:
            at = controls.index(group[0])
            rest = [c for c in controls if not any(c is member for member in group)]
            controls = rest[:at] + wanted + rest[at:]
    return controls


def _on_first_track(carried: list[ControlEvent], inside: list[ControlEvent], notes: list[Note]) -> list[ControlEvent]:
    """Carried state shares one tick, where only one track keeps its order: the channel's first track.

    That track also plays before the channel's later ones, so a change at the cut still wins.
    """
    first: dict[int, int] = {}
    for event in (*carried, *inside, *notes):
        first[event.channel] = min(event.track, first.get(event.channel, event.track))
    return [replace(c, track=first[c.channel]) for c in carried]


_SELECTORS = {101: ("rpn", 0), 100: ("rpn", 1), 99: ("nrpn", 0), 98: ("nrpn", 1)}
_DATA_ENTRY = (6, 38)
_DATA_STEPS = (96, 97)
# Messages that do something once rather than set a state. A slice never sends one again.
_MOMENTARY = (*_DATA_ENTRY, *_DATA_STEPS, 120, 123)


class _Parameters:
    """One channel's RPN and NRPN settings. Their meaning depends on the order of the messages."""

    def __init__(self) -> None:
        self.selected: dict[str, list[ControlEvent | None]] = {"rpn": [None, None], "nrpn": [None, None]}
        self.active: str | None = None
        # For each parameter: its selectors, its data messages and whether one of them is a step.
        self.values: dict[tuple, tuple[list[ControlEvent], list[ControlEvent], bool]] = {}

    def take(self, c: ControlEvent) -> bool:
        """Follow one control change. True when it is accounted for here."""
        if c.control in _SELECTORS:
            self.active, half = _SELECTORS[c.control]
            self.selected[self.active][half] = c
            return True
        if c.control == 121:  # Reset All Controllers selects no parameter
            for control, (kind, half) in _SELECTORS.items():
                self.selected[kind][half] = replace(c, control=control, value=127)
        if c.control not in _DATA_ENTRY + _DATA_STEPS or not self.active:
            return False
        halves = self.selected[self.active]
        number = tuple(127 if half is None else half.value for half in halves)
        if number != (127, 127):
            key = (self.active, *number)
            _selectors, data, stepped = self.values.pop(key, ([], [], False))
            if c.control in _DATA_ENTRY and not stepped:
                data = [e for e in data if e.control != c.control]
            data.append(c)
            self.values[key] = ([half for half in halves if half], data, stepped or c.control in _DATA_STEPS)
        return True

    def selector_bytes(self) -> list[int]:
        return [127 if half is None else half.value for halves in self.selected.values() for half in halves]

    def step_only(self, stepped: set) -> dict[tuple, None]:
        """Stepped parameters with no coarse value (CC 6) here, so what they hold is unknown."""
        return {key: None for key, (_, data, _) in self.values.items()
                if key in stepped and all(e.control != _DATA_ENTRY[0] for e in data)}

    def restore(self, stepped: set = frozenset(), before: list = ()) -> list[ControlEvent]:
        """Set the parameters again, without ``step_only`` ones, and select as the source does unless it has one.

        ``before`` is what the receiver gets ahead of these messages.
        """
        left = self.step_only(stepped)
        now = _Parameters()  # the receiver as these messages reach it
        for c in before:
            now.take(c)
        out: list[ControlEvent] = []
        for key, (selectors, data, _) in self.values.items():
            if key in left:
                continue
            for c in [*selectors, *data]:
                now.take(c)
                out.append(c)
        number = self.active and tuple(127 if half is None else half.value for half in self.selected[self.active])
        if number and (self.active, *number) in left:
            # What it holds is unknown, so leave nothing selected, as before the slice carried anything.
            out += [replace(have, value=127) for halves in now.selected.values() for have in halves
                    if have and have.value != 127]
        elif now.selector_bytes() != self.selector_bytes() or self.active not in (None, now.active):
            for kind in sorted(self.selected, key=lambda kind: kind == self.active):  # the active pair last
                for want, have in zip(self.selected[kind], now.selected[kind]):
                    if want and (kind == self.active or want.value != (127 if have is None else have.value)):
                        out.append(want)
        return [_copy_control(e, 0.0) for e in out]


def _stepped(controls: list[ControlEvent]) -> dict[int, set[tuple]]:
    """The parameters of each channel that the file steps (CC 96/97) anywhere."""
    followed: dict[int, _Parameters] = {}
    for c in sorted(controls, key=lambda item: item.beat):
        if c.kind == "control_change":
            followed.setdefault(c.channel, _Parameters()).take(c)
    return {number: {key for key, (_, _, stepped) in channel.values.items() if stepped}
            for number, channel in followed.items()}


def _warn_left(left: set[tuple]) -> None:
    for channel, kind, msb, lsb in sorted(left, key=str):
        print(f"Warning: channel {channel}: {kind.upper()} {msb},{lsb} is stepped (CC 96/97) with "
              "no coarse value (CC 6), so it may start at a different value in the slice", file=sys.stderr)


def _slice_doc(
    doc: MidiDocument, from_bar: float, to_bar: float, bpb: float, left: set[tuple], carry: bool = True,
) -> MidiDocument:
    s_b = from_bar * bpb
    e_b = to_bar * bpb
    if e_b <= s_b:
        raise ValueError(f"Invalid slice range: {from_bar}..{to_bar}")
    notes: list[Note] = []
    for n in doc.notes:
        n_end = n.start_beat + n.dur_beat
        if n_end <= s_b or n.start_beat >= e_b:
            continue
        ns = max(s_b, n.start_beat) - s_b
        ne = min(e_b, n_end) - s_b
        if ne > ns:
            notes.append(Note(ns, ne - ns, n.pitch, n.velocity, n.channel, n.track))
    # Channel state that is already in force when the slice starts has to travel with
    # it, otherwise a sliced region plays on whatever patch the host defaults to.
    carried: dict[tuple[str, int, int, int | None], ControlEvent] = {}
    latched: dict[int, list[ControlEvent]] = {}
    inside: list[ControlEvent] = []
    parameters: dict[int, _Parameters] = {}
    for c in sorted(doc.controls, key=lambda item: item.beat):
        if c.beat < s_b:
            if not carry:
                continue
            if c.kind == "control_change" and (
                parameters.setdefault(c.channel, _Parameters()).take(c) or c.control in _MOMENTARY
            ):
                continue
            key = (c.kind, c.channel, c.control)
            carried.pop(key, None)
            carried[key] = _copy_control(c, 0.0)
            if c.kind == "program_change":
                latched[c.channel] = [e for e in carried.values() if _is_bank_select(e, c.channel)]
        elif c.beat < e_b:
            inside.append(_copy_control(c, c.beat - s_b))
    state = _order_bank_selects(list(carried.values()), latched)
    stepped = _stepped(doc.controls)
    for number, channel in parameters.items():
        state += channel.restore(stepped.get(number, set()), [c for c in state if c.channel == number])
        left.update((number, *key) for key in channel.step_only(stepped.get(number, set())))
    controls = _on_first_track(state, inside, notes) + inside
    return MidiDocument(
        doc.ticks_per_beat,
        doc.bpm,
        doc.time_signature,
        notes,
        controls,
        tempo_map=_clip_tempo_map(doc.tempo_map, s_b, e_b, doc.bpm),
    )


def slice_midi(
    in_path: Path,
    out_path: Path,
    from_bar: float,
    to_bar: float,
    time_sig: tuple[int, int] | None = None,
) -> Path:
    doc = read_midi(in_path)
    if time_sig:
        doc.time_signature = time_sig
    bpb = beats_per_bar(doc.time_signature)
    left: set[tuple] = set()
    path = write_midi(_slice_doc(doc, from_bar, to_bar, bpb, left), out_path)
    _warn_left(left)
    return path


def rearrange_midi(
    in_path: Path,
    out_path: Path,
    sections: dict[str, tuple[float, float]],
    order: list[str],
    time_sig: tuple[int, int] | None = None,
) -> Path:
    doc = read_midi(in_path)
    if time_sig:
        doc.time_signature = time_sig
    bpb = beats_per_bar(doc.time_signature)
    out_notes: list[Note] = []
    out_controls: list[ControlEvent] = []
    out_tempo: list[tuple[float, int]] = []
    cursor_beat = 0.0
    for name in order:
        if name not in sections:
            raise KeyError(f"Unknown section '{name}'; available: {sorted(sections)}")
        a, b = sections[name]
        # Only a single slice brings settings along; a section here is copied with its own messages.
        part = _slice_doc(doc, a, b, bpb, set(), carry=False)
        for n in part.notes:
            out_notes.append(Note(cursor_beat + n.start_beat, n.dur_beat, n.pitch, n.velocity, n.channel, n.track))
        for c in part.controls:
            out_controls.append(_copy_control(c, cursor_beat + c.beat))
        for beat, tempo in part.tempo_map:
            out_tempo.append((cursor_beat + beat, tempo))
        cursor_beat += (b - a) * bpb
    return write_midi(
        MidiDocument(
            doc.ticks_per_beat,
            doc.bpm,
            doc.time_signature,
            out_notes,
            out_controls,
            tempo_map=out_tempo,
        ),
        out_path,
    )


def split_midi(in_path: Path, out_dir: Path, mode: str = "pitch", split_pitch: int = 60) -> list[Path]:
    doc = read_midi(in_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, list[Note]] = {}
    if mode == "pitch":
        buckets = {"bass": [], "treble": []}
        for n in doc.notes:
            buckets["bass" if n.pitch < split_pitch else "treble"].append(n)
    elif mode == "channel":
        for n in doc.notes:
            buckets.setdefault(f"ch_{n.channel}", []).append(n)
    elif mode == "voice":
        # Greedy monophonic voice peeling (highest pitch priority at each onset)
        voices: list[list[Note]] = []
        for n in sorted(doc.notes, key=lambda x: (x.start_beat, -x.pitch)):
            placed = False
            for v in voices:
                if v[-1].start_beat + v[-1].dur_beat <= n.start_beat + 1e-4:
                    v.append(n)
                    placed = True
                    break
            if not placed:
                voices.append([n])
        buckets = {f"voice_{i}": v for i, v in enumerate(voices)}
    else:
        raise ValueError(f"Unknown split mode: {mode}")

    written: list[Path] = []
    for name, ns in buckets.items():
        if not ns:
            continue
        ch_set = {n.channel for n in ns}
        ctrls = [c for c in doc.controls if c.channel in ch_set]
        p = out_dir / f"{name}.mid"
        write_midi(
            MidiDocument(doc.ticks_per_beat, doc.bpm, doc.time_signature, ns, ctrls, tempo_map=doc.tempo_map),
            p,
        )
        written.append(p)
    return written


def merge_midis(in_paths: list[Path], out_path: Path, bpm: float | None = None) -> Path:
    if not in_paths:
        raise ValueError("merge_midis requires at least one input file")
    docs = [read_midi(p) for p in in_paths]
    merged_notes: list[Note] = []
    merged_controls: list[ControlEvent] = []
    for idx, d in enumerate(docs):
        for n in d.notes:
            merged_notes.append(Note(n.start_beat, n.dur_beat, n.pitch, n.velocity, n.channel, idx))
        for c in d.controls:
            merged_controls.append(
                ControlEvent(
                    beat=c.beat,
                    kind=c.kind,
                    channel=c.channel,
                    track=idx,
                    control=c.control,
                    value=c.value,
                    pitch=c.pitch,
                    program=c.program,
                )
            )
    base = docs[0]
    return write_midi(
        MidiDocument(
            base.ticks_per_beat,
            float(bpm or base.bpm),
            base.time_signature,
            merged_notes,
            merged_controls,
            tempo_map=[] if bpm else base.tempo_map,
        ),
        out_path,
    )


def quantize_midi(
    in_path: Path,
    out_path: Path,
    grid: float = 0.25,
    strength: float = 1.0,
    swing: float = 0.0,
    beats: tuple[float, float] | None = None,
) -> Path:
    if grid <= 0:
        raise ValueError("grid must be > 0")
    strength = float(max(0.0, min(1.0, strength)))
    swing = float(max(0.0, min(0.5, swing)))
    doc = read_midi(in_path)
    out_notes: list[Note] = []
    for n in doc.notes:
        if beats is not None and not beats[0] <= n.start_beat < beats[1]:
            out_notes.append(n)
            continue
        step = round(n.start_beat / grid)
        target = step * grid
        if swing > 0 and (step % 2 == 1):
            target += swing * grid
        new_start = max(0.0, n.start_beat + strength * (target - n.start_beat))
        out_notes.append(Note(new_start, n.dur_beat, n.pitch, n.velocity, n.channel, n.track))
    doc.notes = out_notes
    return write_midi(doc, out_path)


def humanize_midi(
    in_path: Path,
    out_path: Path,
    timing_beats: float = 0.015,
    vel_jitter: int = 8,
    seed: int = 42,
    beats: tuple[float, float] | None = None,
) -> Path:
    rng = np.random.default_rng(seed)
    doc = read_midi(in_path)
    out_notes: list[Note] = []
    for n in doc.notes:
        dt = float(rng.uniform(-timing_beats, timing_beats)) if timing_beats > 0 else 0.0
        dv = int(rng.integers(-vel_jitter, vel_jitter + 1)) if vel_jitter > 0 else 0
        if beats is not None and not beats[0] <= n.start_beat < beats[1]:
            out_notes.append(n)
            continue
        out_notes.append(
            Note(
                start_beat=max(0.0, n.start_beat + dt),
                dur_beat=n.dur_beat,
                pitch=n.pitch,
                velocity=int(max(1, min(127, n.velocity + dv))),
                channel=n.channel,
                track=n.track,
            )
        )
    doc.notes = out_notes
    return write_midi(doc, out_path)


def validate_midi(
    path: Path,
    instrument: str = "generic",
    min_release_beats: float = 0.0,
) -> dict[str, Any]:
    if instrument not in INSTRUMENT_RANGES:
        raise ValueError(f"Unknown instrument '{instrument}'; expected {sorted(INSTRUMENT_RANGES)}")
    lo, hi = INSTRUMENT_RANGES[instrument]
    doc = read_midi(path)
    errors: list[str] = []
    if not doc.notes:
        errors.append("MIDI contains 0 notes")
    if doc.hanging_notes > 0:
        errors.append(f"Found {doc.hanging_notes} unclosed hanging note(s)")
    out_of_range = []
    for n in doc.notes:
        if not (0 <= n.pitch <= 127) or not (1 <= n.velocity <= 127):
            errors.append(f"Invalid MIDI pitch/velocity: {n}")
        if n.channel != 9 and not (lo <= n.pitch <= hi):
            out_of_range.append((round(n.start_beat, 3), n.pitch, midi_note_name(n.pitch)))
        if n.dur_beat < min_release_beats:
            errors.append(f"Note at beat {n.start_beat:.3f} shorter than {min_release_beats}")
    if out_of_range:
        errors.append(
            f"{len(out_of_range)} note(s) outside {instrument} range {lo}..{hi}: {out_of_range[:5]}"
        )
    warning = tempo_warning(doc)
    return {
        **({"warnings": [warning]} if warning else {}),
        "valid": len(errors) == 0,
        "instrument": instrument,
        "range": [lo, hi],
        "note_count": len(doc.notes),
        "errors": errors,
    }


# ---- Pure-Python ABC Notation Parser ----

_KEY_ACCIDENTALS: dict[str, dict[str, int]] = {
    "C": {},
    "G": {"F": 1},
    "D": {"F": 1, "C": 1},
    "A": {"F": 1, "C": 1, "G": 1},
    "E": {"F": 1, "C": 1, "G": 1, "D": 1},
    "B": {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1},
    "F#": {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1, "E": 1},
    "C#": {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1, "E": 1, "B": 1},
    "F": {"B": -1},
    "Bb": {"B": -1, "E": -1},
    "Eb": {"B": -1, "E": -1, "A": -1},
    "Ab": {"B": -1, "E": -1, "A": -1, "D": -1},
    "Db": {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1},
    "Gb": {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1, "C": -1},
    "Cb": {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1, "C": -1, "F": -1},
}

_MODE_REL_MAJOR = {
    "": 0,
    "maj": 0,
    "major": 0,
    "ion": 0,
    "ionian": 0,
    "m": 3,
    "min": 3,
    "minor": 3,
    "aeo": 3,
    "aeolian": 3,
    "dor": -2,
    "dorian": -2,
    "phr": -4,
    "phrygian": -4,
    "lyd": -5,
    "lydian": -5,
    "mix": 5,
    "mixolydian": 5,
    "loc": 1,
    "locrian": 1,
}

_PITCH_CLASSES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_MAJOR_CIRCLE = {0: "C", 7: "G", 2: "D", 9: "A", 4: "E", 11: "B", 6: "F#", 1: "Db", 5: "F", 10: "Bb", 3: "Eb", 8: "Ab"}


def _key_signature_accidentals(key_str: str) -> dict[str, int]:
    m = re.match(r"^([A-Ga-g])([#b]?)\s*(.*)$", key_str.strip())
    if not m:
        return {}
    tonic = m.group(1).upper() + m.group(2)
    rest = m.group(3).strip().lower()
    mode = rest.split()[0] if rest else ""
    if mode not in _MODE_REL_MAJOR:
        mode = ""
    if tonic not in _PITCH_CLASSES and tonic not in _KEY_ACCIDENTALS:
        return {}
    tonic_pc = _PITCH_CLASSES[tonic[0]] + (1 if "#" in tonic else (-1 if "b" in tonic else 0))
    shift = _MODE_REL_MAJOR.get(mode, 0)
    if mode in ("", "maj", "major", "ion", "ionian") and tonic in _KEY_ACCIDENTALS:
        return dict(_KEY_ACCIDENTALS[tonic])
    rel_major_pc = (tonic_pc + shift) % 12
    rel_name = _MAJOR_CIRCLE.get(rel_major_pc, "C")
    return dict(_KEY_ACCIDENTALS.get(rel_name, {}))


def _parse_abc_duration(spec: str, unit_beats: float) -> float:
    if not spec:
        return unit_beats
    if spec == "/":
        return unit_beats * 0.5
    if spec.startswith("/"):
        return unit_beats / float(int(spec[1:] or 2))
    if "/" in spec:
        num_s, den_s = spec.split("/", 1)
        num = int(num_s) if num_s else 1
        den = int(den_s) if den_s else 2
        return unit_beats * (num / den)
    return unit_beats * float(int(spec))


_BAR_DELIMS = re.compile(r"\|\||\|:|:\||\|")
# An ending label: one pass number, or a list of them ("1,2", "1-3").
_VOLTA_RE = re.compile(r"^\s*(?:\[\s*)?(\d+(?:[,-]\d+)*)")
# Each ending costs one pass over the whole tune, so the count has to be bounded or a
# 19-character body can pin the Studio helper for hours.
_MAX_ABC_ENDINGS = 8
# Total expansion work, not just the pass count: eight passes over a maximum-size body
# is 1.6 million characters of parsing inside the single-threaded Studio helper.
_MAX_ABC_EXPANDED = 400_000


# An ending label may stand without a bar line before it.
_LOOSE_VOLTA_RE = re.compile(r"\[(?=\d)")


def _split_abc_bars(body: str) -> list[tuple[str, str]]:
    """Split a voice body into (bar text, the bar line that precedes it).

    An ending label with no bar line starts a part of its own, preceded by a space:
    it is not a bar line, so accidentals carry across it.
    """
    bars: list[tuple[str, str]] = []
    delim = ""
    pos = 0

    def add(text: str, lead: str) -> None:
        cuts = [m.start() for m in _LOOSE_VOLTA_RE.finditer(text)]
        if lead:
            first = len(text) - len(text.lstrip())  # one right after its bar line stays with it
            cuts = [cut for cut in cuts if cut > first]
        for index, (start, end) in enumerate(zip([0, *cuts], [*cuts, len(text)])):
            bars.append((text[start:end], " " if index else lead))

    for m in _BAR_DELIMS.finditer(body):
        add(body[pos : m.start()], delim)
        delim = m.group(0)
        pos = m.end()
    add(body[pos:], delim)
    return bars


def _ending_passes(label: str) -> frozenset[int]:
    """The passes an ending label names. A range past the limit keeps only its ends, to be refused."""
    passes: set[int] = set()
    for part in label.split(","):
        numbers = [int(n) for n in part.split("-")]
        if max(numbers) <= _MAX_ABC_ENDINGS:
            passes.update(range(min(numbers), max(numbers) + 1))
        else:
            passes.update(numbers)
    return frozenset(passes)


def _expand_abc_repeats(body: str, endings_apply: bool = True) -> str:
    """Expand |: ... :| repeats, playing each numbered ending on its own pass.

    No written bar is ever left out: where the ending numbers do not fit their repeats,
    every bar plays on every pass, as if it carried no number.
    """
    parsed: list[tuple[str, str, frozenset[int] | None]] = []
    endings: list[int] = []
    for text, delim in _split_abc_bars(body):
        m = _VOLTA_RE.match(text) if delim else None
        ending = _ending_passes(m.group(1)) if m else None
        if m:
            text = text[m.end() :]
        if ending is not None:
            endings.extend(ending)
        parsed.append((text, delim, ending if endings_apply else None))

    if endings and max(endings) > _MAX_ABC_ENDINGS:
        raise ValueError(
            f"ABC ending number {max(endings)} is above the supported limit of {_MAX_ABC_ENDINGS} endings"
        )
    has_repeat = ":|" in body

    # upto[j]: the highest ending number from parsed index j through the next closing bar line.
    # chain[j]: for a ":|N" bar, the last ending of the ":|N" ":|N+1" run it belongs to.
    upto = [0] * (len(parsed) + 1)
    chain = [0] * len(parsed)
    later: tuple[str, frozenset[int] | None, int] = ("", None, 0)
    # double_after[j]: the "||" that ends the ending at j, if one comes before the next repeat or ending.
    double_after: list[int | None] = [None] * len(parsed)
    double: int | None = None
    for j in range(len(parsed) - 1, -1, -1):
        _text, delim, own = parsed[j]
        double_after[j] = double
        if delim == "||":
            double = j
        elif delim in ("|:", ":|") or own is not None:
            double = None
        last = max(own, default=0) if own else 0
        chain[j] = last
        if delim == ":|" and own and later[0] == ":|" and later[1] and min(later[1]) > last:
            chain[j] = later[2]
        upto[j] = chain[j] if delim == ":|" else max(last, upto[j + 1])
        if delim in ("|:", ":|") or own is not None:
            later = (delim, own, chain[j])

    def passes_from(start: int) -> int:
        """The pass count of the repeat section that starts at parsed index start."""
        if start >= len(parsed):
            return 2
        return max(2, max(parsed[start][2] or (0,)), upto[start + 1])

    repeat_passes = (
        passes_from(i) for i, (_text, delim, _own) in enumerate(parsed) if delim == "|:"
    )
    max_passes = max(repeat_passes, default=passes_from(0) if has_repeat else 1)
    if len(body) * max_passes > _MAX_ABC_EXPANDED:
        raise ValueError(
            f"ABC tune would expand to {len(body) * max_passes} characters, above the supported "
            f"limit of {_MAX_ABC_EXPANDED}; shorten the tune or remove repeats"
        )
    out: list[str] = []
    size = 0
    repeat_start = 0
    passes = passes_from(0) if has_repeat else 1
    pass_no = 1
    ending: frozenset[int] | None = None
    played: set[int] = set()
    i = 0
    while i < len(parsed):
        text, delim, own = parsed[i]
        closing = False
        if delim == "|:" and (pass_no == 1 or i != repeat_start):
            pass_no = 1
            repeat_start = i
            passes = passes_from(i)
            ending = None
        elif delim == ":|" and i != repeat_start:
            reached = bool(own) and 2 <= min(own) <= pass_no
            if pass_no < passes and not reached:
                pass_no += 1
                ending = None
                i = repeat_start
                if not parsed[i][1]:
                    out.append("|")
                    size += 1
                continue
            closing = pass_no >= passes and not (own and chain[i] > max(own))
        if own is not None:
            ending = own
        elif closing:
            ending = None  # the last ":|" closes the section: what follows belongs to no ending
        if not has_repeat or ending is None or pass_no in ending:
            piece = delim + text
            size += len(piece)
            if size > _MAX_ABC_EXPANDED:
                raise ValueError(
                    f"ABC tune would expand to more than {_MAX_ABC_EXPANDED} characters; "
                    "shorten the tune or remove repeats"
                )
            out.append(piece)
            played.add(i)
        if closing:
            after = double_after[i]
            repeat_start = i if own is None else i + 1 if after is None else after
            pass_no = 1
            ending = None
            passes = passes_from(repeat_start)
        i += 1
    if any(text.strip() and i not in played for i, (text, _delim, _own) in enumerate(parsed)):
        return _expand_abc_repeats(body, endings_apply=False)
    return "".join(out)


def abc_to_midi(abc_text: str, out_path: Path) -> Path:
    ts = (4, 4)
    unit_beats = 0.5  # default L:1/8 -> 0.5 quarter beats
    bpm = 120.0
    key_acc: dict[str, int] = {}
    voices: dict[str, list[str]] = {}
    cur_voice = "1"
    in_body = False

    for raw in abc_text.splitlines():
        line = raw.split("%", 1)[0].strip()
        if not line:
            continue
        if len(line) >= 2 and line[1] == ":" and line[0] in "XTMQLKVPZCDORSWHwW":
            tag, val = line[0], line[2:].strip()
            if tag == "M":
                if val == "C":
                    ts = (4, 4)
                elif val == "C|":
                    ts = (2, 2)
                elif "/" in val:
                    ts = parse_time_sig(val)
            elif tag == "L" and "/" in val:
                frac = Fraction(val)
                unit_beats = float(frac * 4)
            elif tag == "Q":
                qm = re.search(r"(?:(\d+/\d+)\s*[=\s]\s*)?(\d+(?:\.\d+)?)", val)
                if qm:
                    ref_beats = float(Fraction(qm.group(1)) * 4) if qm.group(1) else 1.0
                    bpm = float(qm.group(2)) * ref_beats
                    if not bpm > 0:
                        raise ValueError(
                            f"ABC Q: tempo must be a positive number of beats per minute, got {bpm}"
                        )
                    if not 1 <= int(mido.bpm2tempo(bpm)) <= 16777215:
                        raise ValueError(
                            f"ABC Q: tempo {bpm} bpm is outside the MIDI range of "
                            "1..16777215 microseconds per beat"
                        )
            elif tag == "K":
                key_acc = _key_signature_accidentals(val)
                in_body = True
            elif tag == "V":
                cur_voice = val.split()[0] if val else "1"
                in_body = True
            continue
        if in_body or re.search(r"[A-Ga-gzZ|]", line):
            in_body = True
            voices.setdefault(cur_voice, []).append(line)

    if not voices:
        raise ValueError("ABC input contains no music body")

    notes: list[Note] = []
    voice_names = list(voices.keys())
    token_re = re.compile(
        r"(\|\:|\:\||\|\||\||\[|\]|"
        r"(\^{1,2}|_{1,2}|=)?([A-Ga-g])([,']*)([0-9]*(?:/[0-9]*)?)?(-?)|"
        r"([zZ])([0-9]*(?:/[0-9]*)?)?)"
    )

    for v_idx, v_name in enumerate(voice_names):
        # Quoted text is never played, and a bar line or number inside it means nothing.
        body = _expand_abc_repeats(re.sub(r'"[^"]*(?:"|$)', "", " ".join(voices[v_name])))
        beat = 0.0
        bar_acc: dict[tuple[str, int], int] = {}
        tied: dict[int, Note] = {}
        in_chord = False
        chord_start = 0.0
        chord_max_dur = 0.0
        chord_notes: list[tuple[Note, bool]] = []

        pos = 0
        while pos < len(body):
            ch = body[pos]
            if ch.isspace():
                pos += 1
                continue
            m = token_re.match(body, pos)
            if not m:
                pos += 1
                continue
            tok = m.group(0)
            pos = m.end()

            if tok in ("|", "||", "|:", ":|"):
                bar_acc.clear()
                continue
            if tok == "[" and body[pos : pos + 1].isdigit():
                # A numbered ending that survived expansion: never open a chord on it.
                while pos < len(body) and body[pos].isdigit():
                    pos += 1
                continue
            if tok == "[":
                in_chord = True
                chord_start = beat
                chord_max_dur = 0.0
                chord_notes = []
                continue
            if tok == "]":
                in_chord = False
                # optional chord multiplier right after ']'
                cm = re.match(r"([0-9]+(?:/[0-9]*)?|/[0-9]*)", body[pos:])
                mult = 1.0
                if cm:
                    mult = _parse_abc_duration(cm.group(1), 1.0)
                    pos += cm.end()
                for cn, has_tie in chord_notes:
                    cn.dur_beat *= mult
                    chord_max_dur = max(chord_max_dur, cn.dur_beat)
                    if cn.pitch in tied:
                        tied[cn.pitch].dur_beat += cn.dur_beat
                        if not has_tie:
                            tied.pop(cn.pitch)
                    else:
                        notes.append(cn)
                        if has_tie:
                            tied[cn.pitch] = cn
                beat = chord_start + chord_max_dur
                continue
            if m.group(7):  # rest z/Z
                rest_dur = _parse_abc_duration(m.group(8) or "", unit_beats)
                if not in_chord:
                    beat += rest_dur
                continue
            if m.group(3):  # note
                acc_s = m.group(2) or ""
                letter = m.group(3)
                oct_s = m.group(4) or ""
                dur_s = m.group(5) or ""
                has_tie = bool(m.group(6))

                base_upper = letter.upper()
                octave = 4 if letter.isupper() else 5
                octave += oct_s.count("'") - oct_s.count(",")

                if acc_s == "^":
                    acc = 1
                elif acc_s == "^^":
                    acc = 2
                elif acc_s == "_":
                    acc = -1
                elif acc_s == "__":
                    acc = -2
                elif acc_s == "=":
                    acc = 0
                else:
                    acc = bar_acc.get((base_upper, octave), key_acc.get(base_upper, 0))
                if acc_s:
                    bar_acc[(base_upper, octave)] = acc

                midi_pitch = (octave + 1) * 12 + _PITCH_CLASSES[base_upper] + acc
                midi_pitch = max(0, min(127, midi_pitch))
                dur = _parse_abc_duration(dur_s, unit_beats)
                note = Note(
                    start_beat=chord_start if in_chord else beat,
                    dur_beat=dur,
                    pitch=midi_pitch,
                    velocity=88,
                    channel=v_idx % 16,
                    track=v_idx,
                )
                if in_chord:
                    chord_notes.append((note, has_tie))
                    chord_max_dur = max(chord_max_dur, dur)
                else:
                    if midi_pitch in tied:
                        tied[midi_pitch].dur_beat += dur
                        if not has_tie:
                            tied.pop(midi_pitch)
                    else:
                        notes.append(note)
                        if has_tie:
                            tied[midi_pitch] = note
                    beat += dur

    return write_midi(MidiDocument(960, bpm, ts, notes, []), out_path)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PawMusic surgical MIDI & ABC tools")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_lock_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--song", type=Path)
        p.add_argument("--track")

    p = sub.add_parser("inspect")
    p.add_argument("input", type=Path)
    p.add_argument("--bpm", type=float)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("from-json")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--bpm", type=float)
    p.add_argument("--tpb", type=int, default=960)
    add_lock_flags(p)

    p = sub.add_parser("to-json")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)

    p = sub.add_parser("transpose")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--semitones", type=int, required=True)
    p.add_argument("--from-bar", type=float)
    p.add_argument("--to-bar", type=float)
    p.add_argument("--channel", type=int)
    p.add_argument("--include-drums", action="store_true")
    add_lock_flags(p)

    p = sub.add_parser("slice")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--from-bar", type=float, required=True)
    p.add_argument("--to-bar", type=float, required=True)
    p.add_argument("--time-sig")
    add_lock_flags(p)

    p = sub.add_parser("rearrange")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sections", required=True, help="JSON file or inline 'A:0-4,B:4-8'")
    p.add_argument("--order", required=True, help="Comma-separated section order e.g. A,B,A")
    p.add_argument("--time-sig")
    add_lock_flags(p)

    p = sub.add_parser("split")
    p.add_argument("input", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--mode", choices=["pitch", "channel", "voice"], default="pitch")
    p.add_argument("--split-pitch", type=int, default=60)

    p = sub.add_parser("merge")
    p.add_argument("output", type=Path)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--bpm", type=float)
    add_lock_flags(p)

    p = sub.add_parser("quantize")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--grid", type=float, default=0.25)
    p.add_argument("--strength", type=float, default=0.8)
    p.add_argument("--swing", type=float, default=0.0)
    add_lock_flags(p)

    p = sub.add_parser("humanize")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--timing-beats", type=float, default=0.015)
    p.add_argument("--vel-jitter", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    add_lock_flags(p)

    p = sub.add_parser("validate")
    p.add_argument("input", type=Path)
    p.add_argument("--instrument", default="generic", choices=sorted(INSTRUMENT_RANGES))
    p.add_argument("--min-release-beats", type=float, default=0.0)

    p = sub.add_parser("abc-to-midi")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    add_lock_flags(p)

    return ap


def _parse_sections_arg(spec: str) -> dict[str, tuple[float, float]]:
    p = Path(spec)
    if p.is_file():
        raw = json.loads(p.read_text(encoding="utf-8"))
        return {k: (float(v[0]), float(v[1])) for k, v in raw.items()}
    out: dict[str, tuple[float, float]] = {}
    for item in spec.split(","):
        name, span = item.split(":", 1)
        a, b = span.split("-", 1)
        out[name.strip()] = (float(a), float(b))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    _guard_lock(getattr(args, "song", None), getattr(args, "track", None))

    if args.cmd == "inspect":
        info = inspect_midi(args.input, args.bpm)
        print(json.dumps(info, indent=2))
    elif args.cmd == "from-json":
        safe_save.restore(args.input)
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        out = from_json(payload, args.output, bpm=args.bpm, tpb=args.tpb)
        warning = tempo_warning(read_midi(out))
        if warning:
            print(warning, file=sys.stderr)
        print(out)
    elif args.cmd == "to-json":
        guard_output(args.output)
        def encode() -> bytes:
            text = json.dumps(to_json_dict(args.input), indent=2) + "\n"
            return text.replace("\n", os.linesep).encode("utf-8")  # as a text file is written

        _save_file(args.output, encode)
        print(args.output)
    elif args.cmd == "transpose":
        out = transpose_midi(
            args.input, args.output, args.semitones, args.from_bar, args.to_bar, args.channel, args.include_drums
        )
        print(out)
    elif args.cmd == "slice":
        ts = parse_time_sig(args.time_sig) if args.time_sig else None
        print(slice_midi(args.input, args.output, args.from_bar, args.to_bar, ts))
    elif args.cmd == "rearrange":
        ts = parse_time_sig(args.time_sig) if args.time_sig else None
        secs = _parse_sections_arg(args.sections)
        order = [s.strip() for s in args.order.split(",") if s.strip()]
        print(rearrange_midi(args.input, args.output, secs, order, ts))
    elif args.cmd == "split":
        files = split_midi(args.input, args.out_dir, args.mode, args.split_pitch)
        print(json.dumps([str(f) for f in files]))
    elif args.cmd == "merge":
        print(merge_midis(args.inputs, args.output, bpm=args.bpm))
    elif args.cmd == "quantize":
        print(quantize_midi(args.input, args.output, args.grid, args.strength, args.swing))
    elif args.cmd == "humanize":
        print(humanize_midi(args.input, args.output, args.timing_beats, args.vel_jitter, args.seed))
    elif args.cmd == "validate":
        res = validate_midi(args.input, args.instrument, args.min_release_beats)
        print(json.dumps(res, indent=2))
        if not res["valid"]:
            return 1
    elif args.cmd == "abc-to-midi":
        text = args.input.read_text(encoding="utf-8")
        print(abc_to_midi(text, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
