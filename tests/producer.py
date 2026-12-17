"""Verification suite for Tools/project.py and Tools/midi_ops.py."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

import midi_ops
import project


def _expect_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} from {fn.__name__}, but call succeeded")


# 1. Planted failure: refuse init inside PawMusic repo
_expect_raises(ValueError, project.init_song, ROOT / "work/illegal_song")

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    song_dir = tmp_path / "QuestTheme"
    project.init_song(song_dir, name="Quest Theme", bpm=124.0, key="Am", bars=4)
    assert (song_dir / "song.json").is_file()
    assert (song_dir / "memory.md").is_file()
    assert (song_dir / ".git").is_dir()

    # Memory log
    mem_text = project.append_memory(song_dir, "Keep the nylon arpeggio sparse in bars 1-2")
    assert "Keep the nylon arpeggio sparse" in mem_text

    # 2. MIDI creation from JSON + round-trip to JSON + inspect
    lead_mid = song_dir / "midi/lead.mid"
    midi_ops.from_json(
        {
            "bpm": 124,
            "notes": [
                {"beat": 0.0, "dur": 1.0, "pitch": 69, "vel": 96, "ch": 0},
                {"beat": 1.0, "dur": 1.0, "pitch": 72, "vel": 90, "ch": 0},
                {"beat": 2.0, "dur": 1.0, "pitch": 76, "vel": 100, "ch": 0},
                {"beat": 4.0, "dur": 1.0, "pitch": 74, "vel": 92, "ch": 0},
                {"beat": 0.0, "dur": 0.5, "pitch": 36, "vel": 110, "ch": 9},
            ],
            "cc": [{"beat": 0.0, "ch": 0, "control": 11, "value": 105}],
        },
        lead_mid,
    )
    info = midi_ops.inspect_midi(lead_mid)
    assert info["note_count"] == 5 and info["hanging_notes"] == 0
    assert info["channels"] == [0, 9] and info["cc_numbers"] == [11]

    round_json = midi_ops.to_json_dict(lead_mid)
    assert len(round_json["notes"]) == 5 and len(round_json["cc"]) == 1

    # 3. Register track & lock it -> planted failures on locked updates/MIDI edits
    project.add_track(song_dir, "lead", "midi", "midi/lead.mid", gain_db=-1.5, pan=0.1)
    lock_hash = project.lock_track(song_dir, "lead")
    assert len(lock_hash) == 64
    assert project.verify_locks(song_dir) == ["lead"]

    _expect_raises(PermissionError, project.update_track, song_dir, "lead", gain_db=0.0)
    _expect_raises(
        PermissionError,
        lambda: midi_ops.main(
            ["transpose", str(lead_mid), str(lead_mid), "--semitones", "2", "--song", str(song_dir), "--track", "lead"]
        ),
    )

    # 4. Git snapshot -> branch -> edit unlocked track -> checkout main rollback
    drums_mid = song_dir / "midi/drums.mid"
    midi_ops.from_json(
        {"bpm": 124, "notes": [{"beat": 0.0, "dur": 0.25, "pitch": 36, "vel": 100, "ch": 9}]},
        drums_mid,
    )
    project.add_track(song_dir, "drums", "midi", "midi/drums.mid", engine={"type": "synth", "name": "kit"})
    sha_main = project.snapshot(song_dir, "Add locked lead and initial drums")

    project.branch(song_dir, "alt-drums")
    project.update_track(song_dir, "drums", gain_db=-6.0)
    midi_ops.from_json(
        {
            "bpm": 124,
            "notes": [
                {"beat": 0.0, "dur": 0.25, "pitch": 36, "vel": 100, "ch": 9},
                {"beat": 1.0, "dur": 0.25, "pitch": 38, "vel": 95, "ch": 9},
            ],
        },
        drums_mid,
    )
    project.snapshot(song_dir, "Double-hit alt drums")
    assert midi_ops.inspect_midi(drums_mid)["note_count"] == 2

    project.checkout(song_dir, "main")
    assert project.current_commit(song_dir) == sha_main
    assert midi_ops.inspect_midi(drums_mid)["note_count"] == 1
    assert project.load_song(song_dir)["tracks"]["drums"]["gain_db"] == 0.0

    # 5. Surgical MIDI operations
    # Transpose bar 1..2 only, preserving drum channel 9!
    tr_mid = tmp_path / "transposed.mid"
    midi_ops.transpose_midi(lead_mid, tr_mid, semitones=5, from_bar=1.0, to_bar=2.0)
    tr_notes = midi_ops.read_midi(tr_mid).notes
    ch0_pitches = [n.pitch for n in tr_notes if n.channel == 0]
    ch9_pitches = [n.pitch for n in tr_notes if n.channel == 9]
    assert ch0_pitches == [69, 72, 76, 79], ch0_pitches
    assert ch9_pitches == [36], ch9_pitches

    # Slice & rearrange
    sl_mid = tmp_path / "slice.mid"
    midi_ops.slice_midi(lead_mid, sl_mid, 0.0, 1.0)
    assert midi_ops.inspect_midi(sl_mid)["total_beats"] <= 4.0

    re_mid = tmp_path / "rearr.mid"
    midi_ops.rearrange_midi(lead_mid, re_mid, {"A": (0.0, 1.0), "B": (1.0, 2.0)}, ["B", "A"])
    re_notes = [n for n in midi_ops.read_midi(re_mid).notes if n.channel == 0]
    assert re_notes[0].pitch == 74 and re_notes[0].start_beat == 0.0

    # Split (channel & pitch & voice) & Merge
    sp_dir = tmp_path / "split_ch"
    split_files = midi_ops.split_midi(lead_mid, sp_dir, mode="channel")
    assert len(split_files) == 2
    merged = tmp_path / "merged.mid"
    midi_ops.merge_midis(split_files, merged, bpm=124)
    assert midi_ops.inspect_midi(merged)["note_count"] == 5

    # Quantize & seeded Humanize determinism
    unq = tmp_path / "unq.mid"
    midi_ops.from_json(
        {"bpm": 120, "notes": [{"beat": 0.12, "dur": 0.5, "pitch": 60, "vel": 80}, {"beat": 1.04, "dur": 0.5, "pitch": 64, "vel": 80}]},
        unq,
    )
    q_mid = tmp_path / "q.mid"
    midi_ops.quantize_midi(unq, q_mid, grid=0.25, strength=1.0)
    q_starts = [round(n.start_beat, 4) for n in midi_ops.read_midi(q_mid).notes]
    assert q_starts == [0.0, 1.0], q_starts

    h1, h2 = tmp_path / "h1.mid", tmp_path / "h2.mid"
    midi_ops.humanize_midi(q_mid, h1, timing_beats=0.02, vel_jitter=6, seed=99)
    midi_ops.humanize_midi(q_mid, h2, timing_beats=0.02, vel_jitter=6, seed=99)
    assert h1.read_bytes() == h2.read_bytes()

    # Validate: planted out-of-range note for Flint (51..85) MUST fail
    bad_flint = tmp_path / "bad_flint.mid"
    midi_ops.from_json({"bpm": 120, "notes": [{"beat": 0.0, "dur": 0.5, "pitch": 40, "vel": 90}]}, bad_flint)
    val_bad = midi_ops.validate_midi(bad_flint, instrument="Flint")
    assert not val_bad["valid"] and val_bad["errors"]
    val_ok = midi_ops.validate_midi(q_mid, instrument="Flint")
    assert val_ok["valid"]

    # 6. ABC to MIDI (key signature G major -> F#4 = 66, chord + multi-voice + tie + repeat)
    abc_text = """X:1
T:Test Tune
M:4/4
L:1/4
Q:1/4=120
K:G
V:1
|: G F- F [GBd]2 :|
V:2
G,2 D2 | G,2 D2 |
"""
    abc_mid = tmp_path / "abc.mid"
    midi_ops.abc_to_midi(abc_text, abc_mid)
    abc_notes = midi_ops.read_midi(abc_mid).notes
    v1_notes = [n for n in abc_notes if n.channel == 0]
    v2_notes = [n for n in abc_notes if n.channel == 1]
    assert len(v1_notes) > 0 and len(v2_notes) == 4
    # In G major, F is F#4 (66) and tied across F- F -> duration 2 beats!
    f_sharps = [n for n in v1_notes if n.pitch == 66]
    assert len(f_sharps) == 2 and abs(f_sharps[0].dur_beat - 2.0) < 0.05

print("PASS producer")
