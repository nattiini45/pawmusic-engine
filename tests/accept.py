"""Run with -B. Makes temporary notes, never reads a music project."""

import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "Tools"))
import guitar
import mido
import numpy as np
import rack

assert rack.D.is_dir()
for script, args in [
    ("restore.py", ["check"]),
    ("studio.py", ["probe"]),
    ("instruments.py", ["test", "Copper"]),
    ("instruments.py", ["test", "Flint"]),
]:
    subprocess.run(
        [sys.executable, "-B", root / "Tools" / script, *args], check=True, timeout=190
    )
with tempfile.TemporaryDirectory() as work:
    work = Path(work)
    for i, bank in enumerate(
        [
            next((rack.D / "Piano").glob("UprightPianoKW*/*.sfz")),
            rack.D / "VSCO-CE/CelloEnsSusVib.sfz",
            next((rack.D / "Electric").glob("EGuitarFSBS-direct*/*bridge*.sfz")),
        ]
    ):
        mid = work / "pulse.mid"
        rack.midi(mid, [(0.1, 54, 1.0, 86)], 3)
        v = rack.instrument(bank, mid, work / "note.wav")
        assert np.max(abs(v)) > 0.0001 and np.isfinite(v).all()

    # the wheel reaches a sample bank: bent all the way up a note sounds a whole tone higher, plain it does not
    def cents(v, hz):
        x = v[int(0.3 * rack.S) : int(1.0 * rack.S)].mean(axis=1)
        X = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 18))
        F = np.fft.rfftfreq(1 << 18, 1 / rack.S)
        sel = (F > hz * 0.8) & (F < hz * 1.4)
        return float(1200 * np.log2(F[sel][np.argmax(X[sel])] / hz))

    piano = next((rack.D / "Piano").glob("UprightPianoKW*/*.sfz"))
    plain = rack.instrument(piano, mid, work / "plain.wav")
    file = mido.MidiFile(mid)
    file.tracks[0].insert(1, mido.Message("pitchwheel", pitch=8191, time=0))
    file.save(work / "bent.mid")
    bent = rack.instrument(piano, work / "bent.mid", work / "bent.wav")
    hz = 440 * 2 ** ((54 - 69) / 12)
    print("wheel on a sample bank: %+.0f cents bent, %+.0f cents plain" % (cents(bent, hz), cents(plain, hz)))
    assert 150 < cents(bent, hz) < 250 and abs(cents(plain, hz)) < 30
    guitar.probe(work)
print("PASS: offline production path")
