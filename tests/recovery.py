"""Synthetic recovery, including offline gating and a missing stem."""
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import project
import recovery
import spleeter_local
import versions


class Fixture:
    def separate(self, samples):
        return {part: samples.copy() / 5 for part in spleeter_local.PARTS}


def simulate(python, model, source, output):
    _, audio = wavfile.read(source)
    spleeter_local.separate(audio, Fixture(), output, block=16000, overlap=1024, pad=1000)


def verify(tmp):
    source = tmp / "old mix.wav"
    samples = np.stack([np.sin(np.arange(104500) * x) * 0.4 for x in (0.03, 0.04)], axis=1)
    sf.write(source, samples, 48000, subtype="FLOAT")
    before = project.file_sha256(source)
    dest = tmp / "new song"
    with patch.dict(os.environ, PAWMUSIC_SPLEETER_PYTHON=sys.executable, PAWMUSIC_SPLEETER_MODEL=""):
        try:
            recovery.recover(source, dest)
        except ValueError as exc:
            assert "PAWMUSIC_SPLEETER_MODEL" in str(exc)
        else:
            raise AssertionError("Missing model not refused")
        assert not dest.exists()
    with patch.object(recovery, "configuration", return_value=(None, None)):
        with patch.object(recovery, "_run", return_value=None):
            try:
                recovery.recover(source, dest)
            except (FileNotFoundError, sf.LibsndfileError):
                pass
            else:
                raise AssertionError("Missing tracks not refused")
            assert not dest.exists()
        with patch.object(recovery, "_run", side_effect=simulate):
            result = recovery.recover(source, dest)
    assert project.file_sha256(source) == before
    song = project.load_song(dest)
    assert song["recovery"]["original"] == result["original"]
    assert set(song["tracks"]) == set(spleeter_local.PARTS)
    tracks = [sf.read(dest / track["source"])[0] for track in song["tracks"].values()]
    assert all(t.shape == samples.shape for t in tracks)
    assert np.max(np.abs(sum(tracks)[100:-100] - samples[100:-100])) < 0.002
    first = versions.prepare(dest, result["original"])
    mix = sf.read(versions.audio_path(dest, first["audio"]))[0]
    assert np.max(np.abs(mix[:len(samples)] - samples)) < 1e-6
    try:
        recovery.recover(source, dest)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Existing song accepted")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        verify(Path(work))
    print("PASS offline recovery (fixture predictions)")
