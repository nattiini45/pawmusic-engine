"""Verification suite for Tools/ingest.py."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

import ingest
import project

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    song_dir = tmp_path / "HumSong"
    project.init_song(song_dir, name="Hum Song", bpm=120.0, key="Am", bars=2)

    # Synthesize a 3-note harmonic hummed melody (A4=69, C5=72, E5=76) at 44.1 kHz mono
    sr = 44100
    notes_hz = [440.0, 523.251, 659.255]
    segs = []
    for hz in notes_hz:
        t = np.arange(int(0.45 * sr), dtype=np.float32) / sr
        env = np.minimum(1.0, t / 0.02) * np.minimum(1.0, (0.45 - t) / 0.02)
        wave = (0.5 * np.sin(2.0 * math.pi * hz * t) + 0.25 * np.sin(4.0 * math.pi * hz * t)) * env
        segs.append(wave)
        segs.append(np.zeros(int(0.08 * sr), dtype=np.float32))
    hum = np.concatenate(segs)
    raw_hum = tmp_path / "raw_hum.wav"
    sf.write(str(raw_hum), hum, sr, subtype="FLOAT")

    stats = ingest.import_audio(song_dir, raw_hum, name="hum1", mono=True)
    assert stats["sample_rate"] == 48000 and stats["channels"] == 1
    take_wav = Path(stats["file"])
    assert take_wav.is_file()

    out_mid = song_dir / "midi/hum_lead.mid"
    res = ingest.hum_to_midi(take_wav, out_mid, bpm=120.0, min_note_s=0.15)
    assert res["pitches"] == [69, 72, 76], f"Expected [69, 72, 76], got {res}"
    assert out_mid.is_file()

    # A hum recorded with one channel inverted still carries the melody.
    inverted = tmp_path / "inverted.wav"
    sf.write(str(inverted), np.stack([hum, -hum], axis=1), sr, subtype="FLOAT")
    wide = ingest.hum_to_midi(inverted, tmp_path / "inverted.mid", bpm=120.0, min_note_s=0.15)
    assert wide["pitches"] == [69, 72, 76], f"Expected [69, 72, 76], got {wide}"

    # Planted silent input -> 0 notes cleanly
    silent_wav = tmp_path / "silent.wav"
    sf.write(str(silent_wav), np.zeros(48000, dtype=np.float32), 48000, subtype="FLOAT")
    silent_res = ingest.hum_to_midi(silent_wav, tmp_path / "silent.mid")
    assert silent_res["note_count"] == 0 and silent_res["pitches"] == []

print("PASS ingest")
