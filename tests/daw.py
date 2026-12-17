"""Verification suite for Tools/daw.py headless DAW engine."""

from __future__ import annotations

import json
import math
import subprocess as sp
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

import daw
import midi_ops
import project


def _expect_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} from {fn.__name__}, but call succeeded")


with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    song_dir = tmp_path / "BossCue"
    project.init_song(song_dir, name="Boss Cue", bpm=120.0, key="Am", bars=2)

    # Lead MIDI (pluck)
    midi_ops.from_json(
        {
            "bpm": 120,
            "notes": [
                {"beat": 0.0, "dur": 0.9, "pitch": 69, "vel": 100},
                {"beat": 1.0, "dur": 0.9, "pitch": 72, "vel": 95},
                {"beat": 2.0, "dur": 0.9, "pitch": 76, "vel": 105},
                {"beat": 3.0, "dur": 0.9, "pitch": 79, "vel": 100},
                {"beat": 4.0, "dur": 1.8, "pitch": 76, "vel": 98},
            ],
        },
        song_dir / "midi/lead.mid",
    )
    # Bass MIDI (sub_bass) with automation
    midi_ops.from_json(
        {
            "bpm": 120,
            "notes": [
                {"beat": 0.0, "dur": 3.8, "pitch": 45, "vel": 105},
                {"beat": 4.0, "dur": 3.8, "pitch": 43, "vel": 105},
            ],
        },
        song_dir / "midi/bass.mid",
    )
    # Drum MIDI (kit)
    midi_ops.from_json(
        {
            "bpm": 120,
            "notes": [
                {"beat": float(b), "dur": 0.25, "pitch": 36 if b % 2 == 0 else 38, "vel": 110, "ch": 9}
                for b in range(8)
            ],
        },
        song_dir / "midi/drums.mid",
    )

    # Imported 44.1 kHz mono WAV stem to verify automatic resampling to 48 kHz stereo
    sr_44 = 44100
    t_44 = np.arange(int(3.5 * sr_44), dtype=np.float32) / sr_44
    pad_mono = 0.12 * np.sin(2.0 * math.pi * 220.0 * t_44) * np.exp(-0.2 * t_44)
    sf.write(str(song_dir / "stems/pad_44k.wav"), pad_mono, sr_44, subtype="FLOAT")

    project.add_track(
        song_dir,
        "lead",
        "midi",
        "midi/lead.mid",
        engine={"type": "synth", "name": "pluck"},
        sends={"hall": -9.0},
        pan=-0.25,
    )
    project.add_track(
        song_dir,
        "bass",
        "midi",
        "midi/bass.mid",
        engine={"type": "synth", "name": "sub_bass"},
        automation={"gain_db": [[0.0, -3.0], [2.0, 0.0]], "pan": [[0.0, 0.0], [2.0, 0.0]]},
    )
    project.add_track(
        song_dir,
        "drums",
        "midi",
        "midi/drums.mid",
        engine={"type": "synth", "name": "kit"},
        sends={"room": -14.0},
    )
    project.add_track(
        song_dir,
        "pad",
        "stem",
        "stems/pad_44k.wav",
        clips=[{"start_bar": 0.0, "trim_start_s": 0.0, "trim_end_s": 3.0, "fade_in_s": 0.05, "fade_out_s": 0.1, "gain_db": -2.0}],
        pan=0.25,
    )

    # Enable sidechain for Bounce #1
    s = project.load_song(song_dir)
    s["master"]["sidechain"] = {"key_track": "drums", "targets": {"bass": 0.35, "pad": 0.4}, "attack_ms": 5, "release_ms": 120}
    project.save_song(song_dir, s)

    # 1. Bounce #1 -> cold render
    r1 = daw.render_song(song_dir, tag="v1")
    assert set(r1["rendered_tracks"]) == {"lead", "bass", "drums", "pad"}
    assert r1["cached_tracks"] == []
    assert Path(r1["master_wav"]).is_file()
    assert Path(r1["master_flac"]).is_file()
    assert r1["loudness"] is not None and r1["loudness"]["lufs"] < 0.0

    # Verify 48 kHz stereo 24-bit FLAC via ffprobe
    fp = sp.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,sample_rate,channels,bits_per_raw_sample",
            "-of",
            "json",
            r1["master_flac"],
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(fp.stdout)["streams"][0]
    assert stream["codec_name"] == "flac"
    assert int(stream["sample_rate"]) == 48000
    assert int(stream["channels"]) == 2
    assert int(stream["bits_per_raw_sample"]) == 24

    # 2. Bounce #2 -> 100% cache hit & bit-identical WAV
    r2 = daw.render_song(song_dir, tag="v2")
    assert set(r2["cached_tracks"]) == {"lead", "bass", "drums", "pad"}
    assert r2["rendered_tracks"] == []
    w1, _ = sf.read(r1["master_wav"], dtype="float32")
    w2, _ = sf.read(r2["master_wav"], dtype="float32")
    assert float(np.max(np.abs(w1 - w2))) == 0.0

    # 3. Pure linear sum null check (ceiling_db=None, sidechain=None)
    s = project.load_song(song_dir)
    s["master"]["ceiling_db"] = None
    s["master"]["sidechain"] = None
    project.save_song(song_dir, s)
    r_null = daw.render_song(song_dir, tag="null_check", encode_flac=False, measure_loudness=False)
    assert r_null["null_residual_max_abs"] is not None and r_null["null_residual_max_abs"] < 1e-6

    # 4. Tamper test (planted failure): lock lead, mutate 1 byte of midi/lead.mid -> render MUST fail
    project.lock_track(song_dir, "lead")
    lead_bytes = bytearray((song_dir / "midi/lead.mid").read_bytes())
    lead_bytes[-1] ^= 0x01
    (song_dir / "midi/lead.mid").write_bytes(bytes(lead_bytes))
    _expect_raises(ValueError, daw.render_song, song_dir, tag="tampered", encode_flac=False, measure_loudness=False)
    project.unlock_track(song_dir, "lead")

    # 5. Loop seam test (clean wrapped sine vs planted hard-cut jump)
    loop_song = tmp_path / "LoopSong"
    project.init_song(loop_song, name="Loop Test", bpm=120.0, key="C", bars=1)
    # 1 bar at 120 BPM = 2.0s. Smooth 220 Hz tone (440 cycles in 2.0s -> phase wraps cleanly!)
    u = np.arange(int(2.2 * 48000), dtype=np.float32) / 48000
    smooth = 0.2 * np.sin(2.0 * math.pi * 220.0 * u)
    smooth[int(2.0 * 48000) :] = 0.0
    sf.write(str(loop_song / "stems/smooth.wav"), smooth, 48000, subtype="FLOAT")
    project.add_track(loop_song, "smooth", "stem", "stems/smooth.wav")
    ls = project.load_song(loop_song)
    ls["loop"] = {"enabled": True, "start_bar": 0, "end_bar": 1, "tail_wrap_s": 0.5}
    ls["master"]["ceiling_db"] = None
    project.save_song(loop_song, ls)
    r_clean = daw.render_song(loop_song, tag="loop_clean", encode_flac=False, measure_loudness=False)
    assert r_clean["loop_seam"]["loop_frames"] == 96000
    assert r_clean["loop_seam"]["seam_step_max_abs"] < 0.01, r_clean["loop_seam"]

    # Planted discontinuity: abrupt step to +0.5 at end frame while frame 0 is 0.0
    broken = smooth.copy()
    broken[95999] = 0.5
    sf.write(str(loop_song / "stems/smooth.wav"), broken, 48000, subtype="FLOAT")
    r_bad = daw.render_song(loop_song, tag="loop_bad", encode_flac=False, measure_loudness=False)
    assert r_bad["loop_seam"]["seam_step_max_abs"] > 0.4, r_bad["loop_seam"]

    # 6. .dawproject export
    dp_out = tmp_path / "BossCue.dawproject"
    _expect_raises(ValueError, daw.export_dawproject, song_dir, dp_out, tag="v1")
    lead_bytes[-1] ^= 0x01
    (song_dir / "midi/lead.mid").write_bytes(bytes(lead_bytes))
    daw.render_song(song_dir, tag="v1", encode_flac=False, measure_loudness=False, final=True)
    daw.export_dawproject(song_dir, dp_out, tag="v1")
    with zipfile.ZipFile(dp_out) as zf:
        names = set(zf.namelist())
        assert {"metadata.xml", "project.xml", "midi/lead.mid", "audio/lead.wav"}.issubset(names), names

    # 7. Optional real PawMusic runtime check if .runtime is present
    from layout import D

    if (D / "Cedar").is_dir() or (ROOT / "build/Cedar.latest").is_file():
        rt_song = tmp_path / "CedarCheck"
        project.init_song(rt_song, name="Cedar Check", bpm=108.0, key="Am", bars=2)
        midi_ops.from_json(
            {"bpm": 108, "notes": [{"beat": 0.5, "dur": 1.5, "pitch": 57, "vel": 82, "ch": 2}]},
            rt_song / "midi/cedar.mid",
        )
        project.add_track(
            rt_song,
            "cedar",
            "midi",
            "midi/cedar.mid",
            engine={"type": "paw", "name": "Cedar", "preset": "Fireside", "params": {}},
            sends={"hall": -10.0},
        )
        r_cedar = daw.render_song(rt_song, tag="cedar", encode_flac=False, measure_loudness=False)
        assert r_cedar["track_stats"]["cedar"]["peak_dbfs"] > -40.0
        print("Real .runtime Cedar render verified:", r_cedar["track_stats"]["cedar"])
    else:
        print("NOTE: no installed or built Cedar; skipped live Cedar VST3 test in daw.py")

print("PASS daw")
