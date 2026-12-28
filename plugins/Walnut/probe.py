"""Walnut probe: pitch, sustain against the natural fall, tone, soft attack, one note at a time, long-note loop."""

import sys
from pathlib import Path

import mido
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
from plugin_host import load_plugin  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import bankkit as bk

S = 48000
plugin = Path(sys.argv[1])
assert plugin.is_file(), "missing Walnut VST3"
p = load_plugin(str(plugin))
assert p.is_instrument and p.name == "Walnut", p.name
n = lambda t: round(t * S)
db = lambda x: float(10 * np.log10(1e-14 + np.mean(np.square(x))))
hz = lambda m: 440 * 2 ** ((m - 69) / 12)
BASE = dict(level=0.7, tone=0.6, sustain=0.0, release=0.3, soft=0.1, pick=1.0, mono=1.0)


def play(events, seconds, **params):
    for k, v in dict(BASE, **params).items():
        setattr(p, k, v)
    msgs = []
    for t, kind, a, b in sorted(events):
        if kind == "on":
            msgs.append(mido.Message("note_on", note=a, velocity=b, time=t))
        elif kind == "off":
            msgs.append(mido.Message("note_off", note=a, time=t))
        else:
            msgs.append(mido.Message("control_change", control=a, value=b, time=t))
    out = p(msgs, duration=seconds, sample_rate=S, num_channels=2, reset=True)
    assert np.isfinite(out).all() and abs(out).max() < 1.0, abs(out).max()
    return out[0]


def part(x, f, k=1):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 18))
    F = np.fft.rfftfreq(1 << 18, 1 / S)
    a, b = np.searchsorted(F, [k * f * 0.975, k * f * 1.025])
    return float(20 * np.log10(X[a:b].max() + 1e-12))


# 1. pitch across two octaves, both touches
bad = []
for m in range(28, 53):
    for pick in (1.0, 0.0):
        x = play([(0.05, "on", m, 90), (1.4, "off", m, 0)], 1.7, pick=pick, tone=1.0)
        c = bk.pitch(x, m, 0.15, 1.0)
        if abs(c) > 10:
            bad.append((m, pick, round(c, 1)))
print("pitch misses", bad)
assert not bad
# 2. sustain: the natural note falls, the held note stays, for longer than the recording
nat = play([(0.05, "on", 39, 90)], 9.0)
held = play([(0.05, "on", 39, 90)], 9.0, sustain=1.0)
lv = lambda x, t: db(x[n(t) : n(t + 0.4)])
print("natural 0.3/2/6 s: %.1f %.1f %.1f dB; held: %.1f %.1f %.1f dB" % (lv(nat, 0.3), lv(nat, 2), lv(nat, 6), lv(held, 0.3), lv(held, 2), lv(held, 6)))
assert lv(nat, 2) < lv(nat, 0.3) - 5 and lv(nat, 6) < lv(nat, 2) - 10
assert abs(lv(held, 2) - lv(held, 0.3)) < 3.5 and abs(lv(held, 6) - lv(held, 2)) < 3.5
blocks = np.array([db(held[i : i + 12000]) for i in range(n(1.0), n(8.5), 12000)])
assert blocks.max() - blocks.min() < 4, blocks
# 3. tone: closed, the third partial falls well under the fundamental
bright = play([(0.05, "on", 39, 90)], 1.6, tone=1.0)
round_ = play([(0.05, "on", 39, 90)], 1.6, tone=0.16)
tilt = lambda x: part(x[n(0.2) : n(1.2)], hz(39), 3) - part(x[n(0.2) : n(1.2)], hz(39), 1)
print("third partial re fundamental: open %.1f dB, tone 0.16 %.1f dB" % (tilt(bright), tilt(round_)))
assert tilt(round_) < tilt(bright) - 10
# 4. soft rounds the first 15 ms; mono ends the old note, poly lets both ring
hard = play([(0.05, "on", 40, 100)], 0.5, soft=0.0)
soft = play([(0.05, "on", 40, 100)], 0.5, soft=1.0)
assert db(soft[n(0.05) : n(0.065)]) < db(hard[n(0.05) : n(0.065)]) - 6
one = play([(0.05, "on", 33, 90), (0.6, "on", 40, 90)], 1.6, tone=1.0)
two = play([(0.05, "on", 33, 90), (0.6, "on", 40, 90)], 1.6, tone=1.0, mono=0.0)
print("old note under the new: mono %.1f dB, poly %.1f dB" % (part(one[n(0.9) : n(1.5)], hz(33), 2), part(two[n(0.9) : n(1.5)], hz(33), 2)))
assert part(one[n(0.9) : n(1.5)], hz(33), 2) < part(two[n(0.9) : n(1.5)], hz(33), 2) - 15
# 5. expression swells, release ends, a repeat is identical
x = play([(0.0, "cc", 11, 30), (0.05, "on", 35, 90), (1.0, "cc", 11, 127), (2.0, "off", 35, 0)], 3.0, sustain=1.0)
assert lv(x, 1.3) > lv(x, 0.4) + 12 and db(x[n(2.8) :]) < lv(x, 1.3) - 40
again = play([(0.0, "cc", 11, 30), (0.05, "on", 35, 90), (1.0, "cc", 11, 127), (2.0, "off", 35, 0)], 3.0, sustain=1.0)
assert np.array_equal(x, again)
print("Walnut probe passed")
