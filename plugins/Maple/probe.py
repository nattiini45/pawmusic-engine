"""Maple probe: pitch per section, chords, section by channel, expression, tone, long-note loop, release."""

import sys
from pathlib import Path

import mido
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
from plugin_host import load_plugin  # noqa: E402

S = 48000
plugin = Path(sys.argv[1])
assert plugin.is_file(), "missing Maple VST3"
p = load_plugin(str(plugin))
assert p.is_instrument and p.name == "Maple", p.name
n = lambda t: round(t * S)
db = lambda x: float(10 * np.log10(1e-14 + np.mean(np.square(x))))
hz = lambda m: 440 * 2 ** ((m - 69) / 12)
BASE = dict(level=0.7, section=0.0, tone=1.0, attack=0.25, release=0.35, forte=0.75, width=0.0)


def play(events, seconds, **params):
    for k, v in dict(BASE, **params).items():
        setattr(p, k, v)
    msgs = []
    for t, kind, a, b, ch in sorted(events):
        if kind == "on":
            msgs.append(mido.Message("note_on", note=a, velocity=b, channel=ch, time=t))
        elif kind == "off":
            msgs.append(mido.Message("note_off", note=a, channel=ch, time=t))
        else:
            msgs.append(mido.Message("control_change", control=a, value=b, channel=ch, time=t))
    out = p(msgs, duration=seconds, sample_rate=S, num_channels=2, reset=True)
    assert np.isfinite(out).all() and abs(out).max() < 1.0, abs(out).max()
    return out.T


def spectrum(x):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 18))
    return np.fft.rfftfreq(1 << 18, 1 / S), X


def partial(x, f, k=1):
    F, X = spectrum(x)
    a, b = np.searchsorted(F, [k * f * 0.975, k * f * 1.025])
    j = a + int(np.argmax(X[a:b]))
    return float(F[j]), float(20 * np.log10(X[j] + 1e-12))


# 1. pitch: any partial of the first four within 12 cents of its place, across all four sections
bad = []
for m in range(28, 92, 3):
    x = play([(0.05, "on", m, 80, 0), (1.9, "off", m, 0, 0)], 2.2)[:, 0]
    seg = x[n(0.8) : n(1.8)]
    best = min(abs(1200 * np.log2(partial(seg, hz(m), k)[0] / (k * hz(m)))) for k in (1, 2, 3, 4))
    if best > 12:
        bad.append((m, round(best, 1)))
print("pitch misses", bad)
assert not bad
# 2. a four-part chord keeps every voice
chord = [36, 55, 64, 72]
x = play([(0.05, "on", m, 80, 0) for m in chord], 2.5)[:, 0]
lv = [max(partial(x[n(1.0) : n(2.2)], hz(m), k)[1] for k in (1, 2)) for m in chord]
print("chord partial levels dB", [round(v, 1) for v in lv])
assert min(lv) > max(lv) - 30
# 3. channel 3 plays the celli where the keyboard split would have chosen violas
auto = play([(0.05, "on", 60, 80, 0)], 2.0)[:, 0]
celli = play([(0.05, "on", 60, 80, 2)], 2.0)[:, 0]
assert abs(auto - celli).max() > 0.003
# 4. expression: a swell rises smoothly, and quiet is darker
ramp = [(0.0, "cc", 11, 20, 0)] + [(0.3 + 0.02 * i, "cc", 11, 20 + i, 0) for i in range(108)]
x = play(ramp + [(0.05, "on", 48, 90, 0)], 3.2)[:, 0]
print("swell: %.1f dB -> %.1f dB" % (db(x[n(0.15) : n(0.3)]), db(x[n(2.7) : n(3.1)])))
assert db(x[n(2.7) : n(3.1)]) - db(x[n(0.15) : n(0.3)]) > 15
# 5. tone: closing it leaves a round fundamental (third partial of a bass note falls away)
open_ = play([(0.05, "on", 39, 80, 0)], 2.6)[:, 0]
shut = play([(0.05, "on", 39, 80, 0)], 2.6, tone=0.14)[:, 0]
tilt = lambda q: partial(q[n(1.0) : n(2.4)], hz(39), 3)[1] - partial(q[n(1.0) : n(2.4)], hz(39), 1)[1]
print("third partial re fundamental: open %.1f dB, tone 0.14 %.1f dB" % (tilt(open_), tilt(shut)))
assert tilt(shut) < tilt(open_) - 12
# 6. a 16 s note loops without a hole; release ends it; a repeat is identical
long = play([(0.05, "on", 43, 80, 0), (15.0, "off", 43, 0, 0)], 16.5)[:, 0]
blocks = np.array([db(long[i : i + 12000]) for i in range(n(1.5), n(14.6), 12000)])
print("long note level range %.2f dB" % (blocks.max() - blocks.min()))
assert blocks.max() - blocks.min() < 4.5
assert db(long[n(16.2) :]) < db(long[n(5) : n(6)]) - 40
again = play([(0.05, "on", 43, 80, 0), (15.0, "off", 43, 0, 0)], 16.5)[:, 0]
assert np.array_equal(long, again)
print("Maple probe passed")
