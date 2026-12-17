"""Walnut bank: FreePats Finger Bass YR and Picked Bass YR (CC0), tuned, levelled, with an even looped tail."""

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import bankkit as bk
from layout import D

SRC = D / "Bass/FreePats-ElectricBass-YR"
NAMES = ["E", "F", "F#", "G", "G#", "A", "A#", "B", "C", "C#", "D", "D#"]  # E1 (28) upward
TARGET = [0.11, 0.13]
bank = bk.Bank("walnut")
report = []
for layer, folder in enumerate(("finger", "pick")):
    for i, nm in enumerate(NAMES):
        p = SRC / "samples" / folder / (nm + ".flac")
        key = 28 + i
        y = bk.highpass(bk.read(p), 24)
        y = y[bk.onset(y, 0.03, 72) :]
        y[:24] *= np.linspace(0, 1, 24)
        total = len(y) / bk.S
        start, end = max(1.0, min(1.6, total - 1.35)), total - 0.25
        assert end - start > 0.8, (p.name, total)
        y = bk.hold(y, 0.15)
        end, r = bk.best_loop(y, start, end, 0.25, 0.05)
        z, length = bk.loop(y, start, end, 0.25)
        cents = bk.pitch(y, key, 0.15, 1.0)
        if abs(cents) > 40:
            cents = 0.0
        rms = float(np.sqrt(np.mean(z[int(0.05 * bk.S) : int(0.5 * bk.S)] ** 2)))
        bank.add(z, key, layer, 0, TARGET[layer] / rms, cents, length, folder + "/" + p.name)
        report.append((folder, nm, key, round(end, 2), round(r, 2), round(cents, 1)))
bank.close(dict(source="FreePats Finger Bass YR / Picked Bass YR 2019-09-30", licence="CC0 1.0"))
shutil.copyfile(SRC / "LICENSE.txt", "NOTICE.txt")
for row in report:
    print(*row)
