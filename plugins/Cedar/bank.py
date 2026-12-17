"""Cedar bank: Meta Nylon Guitar (CC0), six strings, three touches, trimmed and levelled per note."""

import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import bankkit as bk
from layout import D

SRC = D / "Guitar/Meta-Nylon-Guitar"
STRINGS = ["LowE", "A", "D", "G", "B", "HighE"]
TOUCH = ["Vel01Finger", "Vel02Pick", "Vel03Pick"]
TARGET = [0.050, 0.064, 0.082]  # body RMS on playback at full velocity, per touch
KEEP = [6.0, 6.0, 5.5, 4.5, 4.0, 3.5]  # seconds kept per string
files = sorted(SRC.glob("INSGuitarNylon_String*_01.wav"))
assert len(files) == 348, len(files)
bank = bk.Bank("cedar")
worst = 0.0
for p in files:
    m = re.fullmatch(r"INSGuitarNylon_String(\w+?)_(Vel\d\d\w+?)_([A-G])(s?)(\d)_01\.wav", p.name)
    assert m, p.name
    string, layer = STRINGS.index(m[1]), TOUCH.index(m[2])
    key = bk.NOTES[m[3]] + (1 if m[4] else 0) + 12 * (int(m[5]) + 1)
    # from the open G string up, nothing but the body's thump lies under the note: leave it out, the
    # instrument has its own body (Knock, and channel 10) and the strings stay clean beside it
    f0 = 440 * 2 ** ((key - 69) / 12)
    y = bk.highpass(bk.read(p), 0.72 * f0, 6) if key >= 55 else bk.highpass(bk.read(p), 45)
    y = y[bk.onset(y) :]
    # stop where the string has sunk 52 dB below its start, or at the string's keep length
    w = bk.S // 25
    env = np.sqrt(np.convolve(y * y, np.ones(w) / w, mode="same"))
    low = np.flatnonzero(env[w:] < env[: bk.S // 2].max() * 0.0025)
    end = min(len(y), int(KEEP[string] * bk.S), (int(low[0]) + w) if len(low) else len(y))
    end = max(end, int(0.8 * bk.S)) if len(y) > int(0.8 * bk.S) else len(y)
    y = bk.fade_out(y[:end], min(0.35, end / bk.S * 0.25))
    y[:24] *= np.linspace(0, 1, 24)
    rms = bk.body(y)
    cents = bk.pitch(y, key, 0.1, 0.9)
    if abs(cents) > 70:
        cents = 0.0
    worst = max(worst, abs(cents))
    bank.add(y, key, layer, string, TARGET[layer] / rms, cents, 0, p.name)
bank.close(dict(source="Meta Nylon Guitar", licence="CC0 1.0", strings=STRINGS, touches=TOUCH))
shutil.copyfile(SRC / "LICENSE", "NOTICE.txt")
print("largest tuning correction", round(worst, 1), "cents")
