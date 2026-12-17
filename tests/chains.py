"""Every effect chain in presets/chains loads, stays finite, and rings as long as its notes say.

Sends a click and a short noise burst through each chain as a return and measures the decay (T30 from
the backward-integrated energy, read as RT60). A preset may carry "expect": {"rt60_s": [low, high]}.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import perform

S = perform.S
rng = np.random.default_rng(7)
for file in sorted((perform.PRESETS / "chains").glob("*.json")):
    spec = json.loads(file.read_text(encoding="utf-8"))
    assert spec["name"] == file.stem, file.name
    x = np.zeros((8 * S, 2), "f")
    x[int(0.1 * S) : int(0.15 * S)] = (rng.standard_normal((int(0.05 * S), 2)) * 0.2).astype("f")
    y = perform.chain(spec, x)
    again = perform.chain(file.stem, x)
    assert y.shape == x.shape and np.isfinite(y).all() and np.abs(y).max() > 1e-4, file.stem
    m = y.mean(axis=1).astype("f8")
    e = np.cumsum((m[int(0.16 * S) :] ** 2)[::-1])[::-1]
    d = 10 * np.log10(e / e[0] + 1e-30)
    a, b = int(np.flatnonzero(d < -5)[0]), int(np.flatnonzero(d < -35)[0])
    rt = 2.0 * (b - a) / S
    wet = float(np.sqrt(np.mean(y[int(0.1 * S) : int(0.15 * S)] ** 2)) / np.sqrt(np.mean(x[int(0.1 * S) : int(0.15 * S)] ** 2)))
    side = float(np.sqrt(np.mean((y[:, 0] - y[:, 1]) ** 2)) / (np.sqrt(np.mean((y[:, 0] + y[:, 1]) ** 2)) + 1e-12))
    print("%-10s RT60 %.2f s, level during the burst %.1f dB re input, side/mid %.2f, repeat difference %.1e" % (file.stem, rt, 20 * np.log10(wet + 1e-12), side, float(np.abs(y - again).max())))
    want = spec.get("expect", {}).get("rt60_s")
    if want:
        assert want[0] <= rt <= want[1], (file.stem, rt, want)
    assert side > 0.05, "a return should be wider than its send"
print("PASS chains")
