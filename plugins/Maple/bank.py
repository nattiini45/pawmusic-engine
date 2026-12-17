"""Maple bank: VSCO 2 CE contrabass, cello, viola and violin sustains (CC0), tuned, levelled and looped."""

import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import bankkit as bk
from layout import D

SRC = D / "VSCO-CE/Strings"
PARTS = [("Solo Contrabass/SusNV", 28), ("Cello Section/susvib", 40), ("Viola Section/susvib", 90), ("Violin Section/susVib", 140)]  # folder, rumble filter Hz
TARGET = [0.075, 0.125]
bank = bk.Bank("maple")
report = []
for group, (folder, cut) in enumerate(PARTS):
    for p in sorted((SRC / folder).glob("*.wav")):
        m = re.search(r"_([A-G])(#?)(\d)_v(\d)(?:_(?:rr)?(\d))?\.wav$", p.name)
        assert m, p.name
        if m[5] and m[5] != "1":
            continue
        key = bk.NOTES[m[1]] + (1 if m[2] else 0) + 12 * (int(m[3]) + 2)  # VSCO octave numbers sit one below scientific pitch
        layer = 0 if m[4] == "1" else 1
        y = bk.highpass(bk.read(p), cut)
        y = y[bk.onset(y, 0.02, 720) :]
        y[:144] *= np.linspace(0, 1, 144)
        w = bk.S // 10
        env = np.sqrt(np.convolve(y * y, np.ones(w) / w, mode="same"))
        mid = np.median(env[int(1.2 * bk.S) : int(3.5 * bk.S)])
        low = np.flatnonzero(env[int(2.5 * bk.S) :] < mid * 0.5)
        stop = (int(low[0]) + int(2.5 * bk.S)) / bk.S - 0.5 if len(low) else len(y) / bk.S - 0.8
        start, end = 1.5, min(stop, 6.5)
        if end - start < 1.8:
            start, end = 1.0, max(end, 3.0)
        y = bk.steady(y, start - 0.55, end + 0.1)
        end, r = bk.best_loop(y, start, min(end, len(y) / bk.S - 0.05), 0.55, 0.06)
        z, length = bk.loop(y, start, end, 0.55)
        cents = bk.pitch(y, key, 0.8, 1.2)
        if abs(cents) > 30:
            cents = 0.0
        rms = float(np.sqrt(np.mean(z[int(0.8 * bk.S) :] ** 2)))
        bank.add(z, key, layer, group, TARGET[layer] / rms, cents, length, folder + "/" + p.name)
        report.append((group, p.name, key, layer, round(end, 2), round(r, 2), round(cents, 1)))
bank.close(dict(source="VSCO 2 Community Edition, Strings", licence="CC0 1.0", groups=[f for f, _ in PARTS]))
shutil.copyfile(D / "VSCO-CE/LICENSE", "NOTICE.txt")
for row in report:
    print(*row)
