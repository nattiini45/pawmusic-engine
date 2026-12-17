"""Willow bank: three bodies, tuned, levelled and looped.

group 0  concert flute without vibrato, VSCO 2 CE (CC0), soft and loud layer
group 1  baroque tenor recorder, VCSL (CC0), one layer
group 2  wooden flute: a hollow, breathy voice with its own colour on every note. One zone per semitone
         from A3 to C6, each made from the flute recording that needs the least lifting, played at that
         pitch and voiced to the note's recipe (levels of partials 2-8 below the first).
"""

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import bankkit as bk
from layout import D

FLUTE = D / "Willow/Source/Flute/susNV"
RECORDER = D / "Willow/Source/Recorder"
TARGET = [0.085, 0.14]  # steady RMS on playback: soft, loud
# The wooden flute's voicing: partials 2..8 in dB re the first, at the keys where it was measured on a
# breathy wooden flute; keys in between are interpolated, keys outside take the nearest.
WOODEN = {
    61: [-19, -19, -23, -22, -30, -31, -38],
    63: [-15, -14, -12, -21, -23, -36, -37],
    65: [-26, -17, -34, -29, -34, -42, -44],
    66: [-8, -9, -18, -21, -28, -33, -32],
    68: [-14, -12, -24, -27, -28, -33, -40],
    70: [-8, -12, -20, -27, -30, -34, -36],
    72: [-8, -10, -24, -26, -31, -33, -33],
    77: [-12, -18, -30, -32, -31, -41, -48],
}
bank = bk.Bank("willow")
report = []


def recipe(key):
    ks = sorted(WOODEN)
    return [0.0] + [float(np.interp(key, ks, [WOODEN[k][i] for k in ks])) for i in range(7)]


def prepare(p, cut):
    """Trimmed so that every note speaks alike: the recording starts 30 ms before it reaches half its held level."""
    y = bk.highpass(bk.read(p), cut)
    y = y[bk.onset(y, 0.02, 480) :]
    w = bk.S // 200
    env = np.sqrt(np.convolve(y * y, np.ones(w) / w, mode="same"))
    held = np.median(env[int(0.6 * bk.S) : int(1.6 * bk.S)])
    y = y[max(0, int(np.flatnonzero(env > 0.5 * held)[0]) - int(0.03 * bk.S)) :]
    y[:240] *= np.linspace(0, 1, 240) ** 2
    return y


def finish(y, key, layer, group, target, name, drop=0.5, note=""):
    cents = bk.pitch(y, key, 0.6, 1.2)
    # steady stretch: from 1.1 s to where the player lets go (level well under the middle)
    w = bk.S // 10
    env = np.sqrt(np.convolve(y * y, np.ones(w) / w, mode="same"))
    mid = np.median(env[int(1.0 * bk.S) : int(3.0 * bk.S)])
    low = np.flatnonzero(env[int(2.0 * bk.S) :] < mid * drop)
    stop = (int(low[0]) + int(2.0 * bk.S)) / bk.S - 0.4 if len(low) else len(y) / bk.S - 0.6
    start, end = 1.1, min(stop, 5.6)
    assert end - start > 1.6, (name, start, end)
    y = bk.steady(y, start - 0.3, end + 0.1)
    end, r = bk.best_loop(y, start, end, 0.3)
    z, length = bk.loop(y, start, end, 0.3)
    rms = float(np.sqrt(np.mean(z[int(0.6 * bk.S) :] ** 2)))
    bank.add(z, key, layer, group, target / rms, cents, length, name)
    report.append((group, name, key, layer, round(end, 2), round(r, 3), round(cents, 1), note))


flutes = {}
files = sorted(FLUTE.glob("LDFlute_susNV_*.wav"))
assert len(files) == 19, len(files)
for p in files:
    m = re.fullmatch(r"LDFlute_susNV_([A-G])(#?)(\d)_v(\d)_1\.wav", p.name)
    assert m, p.name
    key = bk.NOTES[m[1]] + (1 if m[2] else 0) + 12 * (int(m[3]) + 2)  # VSCO octave numbers sit one below scientific pitch
    layer = 0 if m[4] == "1" else 1
    y = prepare(p, 150)
    flutes[(key, layer)] = (y, bk.pitch(y, key, 0.6, 1.2), p.name)
    finish(y, key, layer, 0, TARGET[layer], "susNV/" + p.name)
files = sorted((RECORDER / "Sustain").glob("TenRecorder_Sus_*_rr1_Main.wav"))
assert len(files) == 13, len(files)
for p in files:
    m = re.fullmatch(r"TenRecorder_Sus_([A-G])(#?)(\d)_rr1_Main\.wav", p.name)
    assert m, p.name
    key = bk.NOTES[m[1]] + (1 if m[2] else 0) + 12 * (int(m[3]) + 2)  # VCSL names sit an octave low too
    finish(prepare(p, 180), key, 0, 1, TARGET[0], "Sustain/" + p.name, drop=0.2)
for key in range(57, 85):
    best = None
    for layer in (0, 1):
        src = min((k for k, l in flutes if l == layer), key=lambda k: (abs(k - key), k))
        if abs(src - key) > 3:
            continue
        y, cents, name = flutes[(src, layer)]
        y = bk.repitch(y, key - src - cents / 100)
        v, moved = bk.voice(y, key, 0.0, recipe(key), limit=18.0, first=0.15, span=1.3, cut=32.0)
        lift = sum(max(0.0, g) for g in moved) + 0.3 * sum(max(0.0, -g) for g in moved)
        if best is None or lift < best[0]:
            best = (lift, v, name, moved)
    assert best, key
    finish(best[1], key, 0, 2, TARGET[0], "wooden/" + best[2], note=str(best[3]))
vcsl = json.loads((RECORDER / "provenance.json").read_text(encoding="utf-8"))
bank.close(dict(flute=dict(source="VSCO 2 Community Edition, Woodwinds/Flute/susNV", licence="CC0 1.0", commit="440300901dfe9275fd84e0b7763af1f8443ae62e"), recorder=dict(source="VCSL, " + vcsl["path"] + "/Sustain", licence="CC0 1.0", commit=vcsl["commit"]), wooden=dict(source="the flute recordings, one per semitone, voiced", recipes_db={str(k): v for k, v in WOODEN.items()})))
shutil.copyfile(D / "Willow/Source/LICENSE", "NOTICE.txt")
for row in report:
    print(*row)
