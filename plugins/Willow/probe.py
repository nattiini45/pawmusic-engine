"""Willow probe: pitch, slur against tongued attack, vibrato depth and rate, dynamics, air, long-note loop."""

import sys
from pathlib import Path

import mido
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
from plugin_host import load_plugin  # noqa: E402

S = 48000
plugin = Path(sys.argv[1])
assert plugin.is_file(), "missing Willow VST3"
p = load_plugin(str(plugin))
assert p.is_instrument and p.name == "Willow", p.name
n = lambda t: round(t * S)
db = lambda x: float(10 * np.log10(1e-14 + np.mean(np.square(x))))
hz = lambda m: 440 * 2 ** ((m - 69) / 12)
BASE = dict(level=0.7, tone=0.8, air=0.3, vibrato=0.0, rate=0.5, delay=0.4, attack=0.15, release=0.3, glide=0.2, forte=0.8, body=0.0)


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


def track(x, m, hop=240, win=4096):
    """Fundamental frequency and level over time."""
    w = np.hanning(win)
    F = np.fft.rfftfreq(1 << 15, 1 / S)
    lo, hi = np.searchsorted(F, [hz(m) * 0.94, hz(m) * 1.06])
    f, a = [], []
    for i in range(0, len(x) - win, hop):
        X = np.abs(np.fft.rfft(x[i : i + win] * w, 1 << 15))
        j = lo + int(np.argmax(X[lo:hi]))
        al, be, ga = np.log(X[j - 1 : j + 2] + 1e-12)
        f.append((j + 0.5 * (al - ga) / (al - 2 * be + ga)) * S / (1 << 15))
        a.append(X[j])
    return np.array(f), np.array(a)


# 1. pitch over the range, both dynamics of the flute and the recorder body
bad = []
for m in list(range(60, 97, 2)):
    for vel, body in ((70, 0.0), (120, 0.0), (80, 1.0)):
        if body and m > 86:
            continue
        x = play([(0.05, "on", m, vel), (1.2, "off", m, 0)], 1.5, body=body)
        f, _ = track(x[n(0.4) : n(1.1)], m)
        c = 1200 * np.log2(np.median(f) / hz(m))
        if abs(c) > 9:
            bad.append((m, vel, body, round(float(c), 1)))
print("pitch misses", bad)
assert not bad
flute_c = play([(0.05, "on", 72, 80), (1.2, "off", 72, 0)], 1.5, air=0.0)
recorder_c = play([(0.05, "on", 72, 80), (1.2, "off", 72, 0)], 1.5, air=0.0, body=1.0)
assert abs(flute_c - recorder_c).max() > 0.01
# 2. a slur has no dip between the notes; two tongued notes do
slur = play([(0.05, "on", 70, 90), (0.80, "on", 72, 90), (0.82, "off", 70, 0), (1.6, "off", 72, 0)], 2.0)
tong = play([(0.05, "on", 70, 90), (0.70, "off", 70, 0), (0.80, "on", 72, 90), (1.6, "off", 72, 0)], 2.0)
dip = lambda x: db(x[n(0.76) : n(0.80)]) - db(x[n(0.5) : n(0.7)])
print("level at the join re held note: slur %.1f dB, tongued %.1f dB" % (db(slur[n(0.80) : n(0.86)]) - db(slur[n(0.5) : n(0.7)]), dip(tong)))
assert db(slur[n(0.80) : n(0.86)]) - db(slur[n(0.5) : n(0.7)]) > -4 and dip(tong) < -8
# 3. vibrato: the wheel sets depth, the parameter sets rate, onset is delayed
x = play([(0.0, "cc", 1, 64), (0.05, "on", 70, 90), (2.9, "off", 70, 0)], 3.0, rate=0.5, delay=0.5)
f, a = track(x, 70)
cents = 1200 * np.log2(f / hz(70))
early, late = cents[int(0.1 * 200) : int(0.35 * 200)], cents[int(1.2 * 200) : int(2.6 * 200)]
sp = np.abs(np.fft.rfft((late - late.mean()) * np.hanning(len(late)), 4096))
fr = np.fft.rfftfreq(4096, 240 / S)
sel = (fr > 3) & (fr < 9)
rate = float(fr[sel][np.argmax(sp[sel])])
lvl = 20 * np.log10(a[int(1.2 * 200) : int(2.6 * 200)])
print("vibrato early +-%.1f c, late +-%.1f c at %.2f Hz, loudness swing +-%.2f dB" % (early.std() * 1.414, late.std() * 1.414, rate, lvl.std() * 1.414))
assert early.std() * 1.414 < 6 and 20 < late.std() * 1.414 < 42 and 5.0 < rate < 6.6 and lvl.std() > 0.5
flat = play([(0.05, "on", 70, 90), (2.9, "off", 70, 0)], 3.0)
f0, _ = track(flat, 70)
assert (1200 * np.log2(f0[240:520] / hz(70))).std() < 4
# 4. expression: quieter, and the upper partials fall away faster than the fundamental
loud = play([(0.0, "cc", 11, 127), (0.05, "on", 67, 90), (1.4, "off", 67, 0)], 1.6, air=0.0)
quiet = play([(0.0, "cc", 11, 30), (0.05, "on", 67, 90), (1.4, "off", 67, 0)], 1.6, air=0.0)


def bright(x):
    seg = x[n(0.5) : n(1.3)]
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    F = np.fft.rfftfreq(len(seg), 1 / S)
    part = lambda k: X[(F > k * hz(67) * 0.97) & (F < k * hz(67) * 1.03)].max()
    return 20 * np.log10((part(3) + part(4) + part(5)) / part(1))


print("expression 127 / 30: level %.1f / %.1f dB, partials 3-5 re fundamental %.1f / %.1f dB" % (db(loud[n(0.5) : n(1.3)]), db(quiet[n(0.5) : n(1.3)]), bright(loud), bright(quiet)))
assert db(loud[n(0.5) : n(1.3)]) - db(quiet[n(0.5) : n(1.3)]) > 10 and bright(loud) > bright(quiet) + 3
# 5. air adds breath between the partials
dry = play([(0.05, "on", 70, 90), (1.4, "off", 70, 0)], 1.6, air=0.0)
wet = play([(0.05, "on", 70, 90), (1.4, "off", 70, 0)], 1.6, air=0.8)


def floor(x):
    seg = x[n(0.5) : n(1.3)]
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    F = np.fft.rfftfreq(len(seg), 1 / S)
    gaps = [(F > (k + 0.35) * hz(70)) & (F < (k + 0.65) * hz(70)) for k in range(1, 6)]
    return 20 * np.log10(np.median(np.concatenate([X[g] for g in gaps])) / X.max())


print("floor between partials re fundamental: air 0 %.1f dB, air 0.8 %.1f dB" % (floor(dry), floor(wet)))
assert floor(wet) > floor(dry) + 10
# 6. a 14 s note loops without a step or a hole, and a repeat is identical
long = play([(0.05, "on", 72, 90), (13.5, "off", 72, 0)], 14.0, air=0.0)
blocks = np.array([db(long[i : i + 12000]) for i in range(n(1.0), n(13.0), 12000)])
jump = np.abs(np.diff(long[n(1.0) : n(13.2)])).max() / np.abs(long[n(1.0) : n(13.2)]).max()
print("long note level range %.2f dB, largest sample step %.3f of peak" % (blocks.max() - blocks.min(), jump))
assert blocks.max() - blocks.min() < 3.0 and jump < 0.35
assert db(long[n(13.9) :]) < db(long[n(5) : n(6)]) - 40
again = play([(0.05, "on", 72, 90), (13.5, "off", 72, 0)], 14.0, air=0.0)
assert np.array_equal(long, again)
print("Willow probe passed")
