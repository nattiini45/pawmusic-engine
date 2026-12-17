"""Surgical MIDI inspection, transformation, validation, and ABC-to-MIDI tools."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import mido
import numpy as np
import project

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


def read_midi(path: Path) -> MidiDocument:
    return _read_events(mido.MidiFile(str(path)))


def _read_events(mid: mido.MidiFile) -> MidiDocument:
    tpb = mid.ticks_per_beat or 480
    bpm = 120.0
    ts = (4, 4)
    notes: list[Note] = []
    controls: list[ControlEvent] = []
    hanging = 0

    for t_idx, track in enumerate(mid.tracks):
        tick = 0
        active: dict[tuple[int, int], list[tuple[float, int]]] = {}
        for msg in track:
            tick += msg.time
            beat = tick / tpb
            if msg.is_meta:
                if msg.type == "set_tempo" and tick == 0:
                    bpm = round(float(mido.tempo2bpm(msg.tempo)), 4)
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
    return MidiDocument(
        ticks_per_beat=tpb,
        bpm=bpm,
        time_signature=ts,
        notes=notes,
        controls=controls,
        hanging_notes=hanging,
    )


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
            raw_events.append(
                (0, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(doc.bpm), time=0))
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
    mid.save(str(out_path))
    return out_path


def inspect_midi(path: Path, bpm_override: float | None = None) -> dict[str, Any]:
    mid = mido.MidiFile(str(path))
    doc = _read_events(mid)
    bpm = float(bpm_override) if bpm_override else doc.bpm
    bpb = beats_per_bar(doc.time_signature)
    end_beat = max([n.start_beat + n.dur_beat for n in doc.notes], default=0.0)
    # End-of-track deltas can extend past the last note release.
    end_tick = max((sum(msg.time for msg in track) for track in mid.tracks), default=0)
    end_beat = max(end_beat, end_tick / doc.ticks_per_beat)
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
    return {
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


def from_json(payload: dict[str, Any], out_path: Path, bpm: float | None = None, tpb: int = 960) -> Path:
    tpb = int(payload.get("ticks_per_beat", tpb))
    use_bpm = float(bpm or payload.get("bpm", 120.0))
    ts = tuple(payload.get("time_signature", [4, 4]))
    unit = payload.get("unit", "beats")
    scale = (use_bpm / 60.0) if unit == "seconds" else 1.0

    notes: list[Note] = []
    for row in payload.get("notes", []):
        if isinstance(row, dict):
            s = float(row.get("beat", row.get("start", row.get("start_beat", 0.0)))) * scale
            d = float(row.get("dur", row.get("duration", row.get("dur_beat", 0.5)))) * scale
            p = int(row.get("pitch", row.get("note", 60)))
            v = int(row.get("vel", row.get("velocity", 90)))
            ch = int(row.get("ch", row.get("channel", 0)))
            tr = int(row.get("track", 0))
        else:
            s, p, d, v = float(row[0]) * scale, int(row[1]), float(row[2]) * scale, int(row[3])
            ch = int(row[4]) if len(row) > 4 else 0
            tr = int(row[5]) if len(row) > 5 else 0
        notes.append(Note(start_beat=s, dur_beat=max(1.0 / tpb, d), pitch=p, velocity=v, channel=ch, track=tr))

    controls: list[ControlEvent] = []
    for c in payload.get("cc", []):
        controls.append(
            ControlEvent(
                beat=float(c.get("beat", 0.0)) * scale,
                kind="control_change",
                channel=int(c.get("ch", c.get("channel", 0))),
                track=int(c.get("track", 0)),
                control=int(c["control"]),
                value=int(c["value"]),
            )
        )
    for pc in payload.get("programs", []):
        controls.append(ControlEvent(
            beat=float(pc.get("beat", 0)) * scale,
            kind="program_change",
            channel=int(pc.get("ch", pc.get("channel", 0))),
            track=int(pc.get("track", 0)),
            program=int(pc["program"]),
        ))
    for w in payload.get("wheel", []):
        controls.append(
            ControlEvent(
                beat=float(w.get("beat", 0.0)) * scale,
                kind="pitchwheel",
                channel=int(w.get("ch", w.get("channel", 0))),
                track=int(w.get("track", 0)),
                pitch=int(w["pitch"]),
            )
        )

    doc = MidiDocument(
        ticks_per_beat=tpb,
        bpm=use_bpm,
        time_signature=(int(ts[0]), int(ts[1])),
        notes=notes,
        controls=controls,
    )
    return write_midi(doc, out_path)


def to_json_dict(path: Path) -> dict[str, Any]:
    doc = read_midi(path)
    return {
        "ticks_per_beat": doc.ticks_per_beat,
        "bpm": doc.bpm,
        "time_signature": list(doc.time_signature),
        "unit": "beats",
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
) -> Path:
    mid = mido.MidiFile(str(in_path))
    doc = _read_events(mid)
    bpb = beats_per_bar(doc.time_signature)
    start_b = from_bar * bpb if from_bar is not None else -1e9
    end_b = to_bar * bpb if to_bar is not None else 1e9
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
    mid.save(str(out_path))
    return out_path


def _slice_doc(doc: MidiDocument, from_bar: float, to_bar: float, bpb: float) -> MidiDocument:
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
    controls: list[ControlEvent] = []
    for c in doc.controls:
        if s_b <= c.beat < e_b:
            controls.append(
                ControlEvent(
                    beat=c.beat - s_b,
                    kind=c.kind,
                    channel=c.channel,
                    track=c.track,
                    control=c.control,
                    value=c.value,
                    pitch=c.pitch,
                    program=c.program,
                )
            )
    return MidiDocument(doc.ticks_per_beat, doc.bpm, doc.time_signature, notes, controls)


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
    return write_midi(_slice_doc(doc, from_bar, to_bar, bpb), out_path)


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
    cursor_beat = 0.0
    for name in order:
        if name not in sections:
            raise KeyError(f"Unknown section '{name}'; available: {sorted(sections)}")
        a, b = sections[name]
        part = _slice_doc(doc, a, b, bpb)
        for n in part.notes:
            out_notes.append(Note(cursor_beat + n.start_beat, n.dur_beat, n.pitch, n.velocity, n.channel, n.track))
        for c in part.controls:
            out_controls.append(
                ControlEvent(
                    beat=cursor_beat + c.beat,
                    kind=c.kind,
                    channel=c.channel,
                    track=c.track,
                    control=c.control,
                    value=c.value,
                    pitch=c.pitch,
                    program=c.program,
                )
            )
        cursor_beat += (b - a) * bpb
    return write_midi(
        MidiDocument(doc.ticks_per_beat, doc.bpm, doc.time_signature, out_notes, out_controls),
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
        write_midi(MidiDocument(doc.ticks_per_beat, doc.bpm, doc.time_signature, ns, ctrls), p)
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
        ),
        out_path,
    )


def quantize_midi(
    in_path: Path,
    out_path: Path,
    grid: float = 0.25,
    strength: float = 1.0,
    swing: float = 0.0,
) -> Path:
    if grid <= 0:
        raise ValueError("grid must be > 0")
    strength = float(max(0.0, min(1.0, strength)))
    swing = float(max(0.0, min(0.5, swing)))
    doc = read_midi(in_path)
    out_notes: list[Note] = []
    for n in doc.notes:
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
) -> Path:
    rng = np.random.default_rng(seed)
    doc = read_midi(in_path)
    out_notes: list[Note] = []
    for n in doc.notes:
        dt = float(rng.uniform(-timing_beats, timing_beats)) if timing_beats > 0 else 0.0
        dv = int(rng.integers(-vel_jitter, vel_jitter + 1)) if vel_jitter > 0 else 0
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
    return {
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
    cleaned = key_str.strip().split()[0] if key_str.strip() else "C"
    m = re.match(r"^([A-Ga-g])([#b]?)(.*)$", cleaned)
    if not m:
        return {}
    tonic = m.group(1).upper() + m.group(2)
    mode = m.group(3).lower()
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


def _expand_abc_repeats(body: str) -> str:
    # Handle simple |: ... :| repeats safely per voice line
    if ":|" not in body:
        return body
    out: list[str] = []
    idx = 0
    while idx < len(body):
        end = body.find(":|", idx)
        if end == -1:
            out.append(body[idx:])
            break
        start = body.rfind("|:", idx, end)
        if start == -1:
            seg = body[idx:end]
            out.append(seg + " | " + seg)
        else:
            out.append(body[idx:start])
            seg = body[start + 2 : end]
            out.append(seg + " | " + seg)
        idx = end + 2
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
        if len(line) >= 2 and line[1] == ":" and line[0] in "XTMQLKVPZCDORSWH":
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
                qm = re.search(r"(?:(\d+/\d+)\s*=\s*)?(\d+(?:\.\d+)?)", val)
                if qm:
                    ref_beats = float(Fraction(qm.group(1)) * 4) if qm.group(1) else 1.0
                    bpm = float(qm.group(2)) * ref_beats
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
        body = _expand_abc_repeats(" ".join(voices[v_name]))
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
            if ch == '"':
                end_q = body.find('"', pos + 1)
                pos = (end_q + 1) if end_q != -1 else len(body)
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
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        out = from_json(payload, args.output, bpm=args.bpm, tpb=args.tpb)
        print(out)
    elif args.cmd == "to-json":
        guard_output(args.output)
        data = to_json_dict(args.input)
        args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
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
