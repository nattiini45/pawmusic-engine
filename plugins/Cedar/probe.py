"""Cedar probe: pitch, one voice per string, ringing neighbours, touch, damping, release and pedal."""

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
assert plugin.is_file(), "missing Cedar VST3"
p = load_plugin(str(plugin))
assert p.is_instrument and p.name == "Cedar", p.name
n = lambda t: round(t * S)
db = lambda x: float(10 * np.log10(1e-14 + np.mean(np.square(x))))


def play(events, seconds, **params):
    base = dict(level=0.7, tone=1.0, damp=0.0, release=0.35, touch=0.5, width=0.25, body=0.5, tune=0.0, thumb=0.0, knock=0.0, bass=0.5, pluck=0.0, nail=0.0, ring=0.0, linger=0.35)
    for k, v in dict(base, **params).items():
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


def peak_hz(x, lo, hi):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 17))
    F = np.fft.rfftfreq(1 << 17, 1 / S)
    a, b = np.searchsorted(F, [lo, hi])
    return float(F[a + np.argmax(X[a:b])])


def band(x, hz):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 16))
    F = np.fft.rfftfreq(1 << 16, 1 / S)
    a, b = np.searchsorted(F, [hz * 0.97, hz * 1.03])
    return float(20 * np.log10(X[a:b].max() + 1e-12))


hz = lambda m: 440 * 2 ** ((m - 69) / 12)
# 1. every semitone of the range sounds at its pitch (median over the clear partials)
bad = []
for m in range(38, 84):
    x = play([(0.05, "on", m, 90, 0), (1.3, "off", m, 0, 0)], 1.6)[:, 0]
    c = bk.pitch(x, m, 0.15, 0.9)
    if abs(c) > 9:
        bad.append((m, round(c, 1)))
print("pitch misses", bad)
assert not bad
# 2. same string: the second note stops the first. Bb4 then Ab4 both live on the high E string
x = play([(0.05, "on", 70, 96, 0), (0.60, "on", 68, 96, 0)], 1.6)[:, 0]
before, after = band(x[n(0.35) : n(0.58)], hz(70)), band(x[n(0.80) : n(1.03)], hz(70))
print("same string cut dB", round(after - before, 1))
assert after - before < -25
# 3. neighbouring strings: Bb4 (high E) keeps ringing under Eb4 (B string)
x = play([(0.05, "on", 70, 96, 0), (0.60, "on", 63, 96, 0)], 1.6)[:, 0]
before, after = band(x[n(0.35) : n(0.58)], hz(70)), band(x[n(0.80) : n(1.03)], hz(70))
print("neighbour ring dB", round(after - before, 1))
assert after - before > -14
# 4. a forced string (channel 4 = G string) differs from the automatic choice for Eb4
a = play([(0.05, "on", 63, 90, 0)], 1.0)[:, 0]
g = play([(0.05, "on", 63, 90, 3)], 1.0)[:, 0]
assert abs(a - g).max() > 0.002
# 5. touch: louder notes are brighter as well as louder
soft = play([(0.05, "on", 57, 30, 0)], 1.0)[:, 0]
hard = play([(0.05, "on", 57, 124, 0)], 1.0)[:, 0]
tilt = lambda x: band(x[n(0.07) : n(0.4)], hz(57) * 6) - band(x[n(0.07) : n(0.4)], hz(57))
print("level soft/hard dB", round(db(soft), 1), round(db(hard), 1), "tilt", round(tilt(soft), 1), round(tilt(hard), 1))
assert db(hard) - db(soft) > 8 and tilt(hard) > tilt(soft) + 3
# 6. damping shortens the ring; release ends a note; the pedal holds it
ring = play([(0.05, "on", 52, 90, 0)], 2.0)[:, 0]
damped = play([(0.05, "on", 52, 90, 0)], 2.0, damp=0.6)[:, 0]
lifted = play([(0.05, "on", 52, 90, 0), (0.5, "off", 52, 0, 0)], 2.0)[:, 0]
held = play([(0.02, "cc", 64, 127, 0), (0.05, "on", 52, 90, 0), (0.5, "off", 52, 0, 0)], 2.0)[:, 0]
tail = lambda x: db(x[n(1.2) : n(1.6)])
print("tail ring/damped/lifted/held dB", *(round(tail(q), 1) for q in (ring, damped, lifted, held)))
assert tail(damped) < tail(ring) - 12 and tail(lifted) < tail(ring) - 30 and abs(tail(held) - tail(ring)) < 1.5
# 6b. the thumb rounds the wound strings and leaves the trebles alone
low_open = play([(0.05, "on", 45, 90, 0)], 1.2)[:, 0]
low_round = play([(0.05, "on", 45, 90, 0)], 1.2, thumb=0.9)[:, 0]
high_open = play([(0.05, "on", 70, 90, 0)], 1.2)[:, 0]
high_round = play([(0.05, "on", 70, 90, 0)], 1.2, thumb=0.9)[:, 0]
third = lambda x: band(x[n(0.07) : n(0.5)], hz(45) * 3) - band(x[n(0.07) : n(0.5)], hz(45))
print("wound string, third partial re fundamental: open %.1f dB, thumb %.1f dB" % (third(low_open), third(low_round)))
assert third(low_round) < third(low_open) - 8 and np.array_equal(high_open, high_round)
# 7. lowered tuning reaches below the standard range; a repeated render is identical
low = play([(0.05, "on", 39, 90, 0)], 1.0, tune=-1.0)[:, 0]
assert abs(1200 * np.log2(peak_hz(low[n(0.12) : n(0.8)], 60, 100) / hz(39))) < 12
one = play([(0.05, "on", 60, 80, 0), (0.3, "on", 60, 80, 0), (0.55, "on", 60, 80, 0)], 1.0)
two = play([(0.05, "on", 60, 80, 0), (0.3, "on", 60, 80, 0), (0.55, "on", 60, 80, 0)], 1.0)
assert np.array_equal(one, two)
# round robin: three strikes of one pitch are not copies of each other
s1, s2 = one[n(0.05) : n(0.25), 0], one[n(0.30) : n(0.50), 0]
print("repeat correlation", round(float(np.corrcoef(s1, s2)[0, 1]), 3))
assert np.corrcoef(s1, s2)[0, 1] < 0.98
# 8. the body: channel 10 knocks on it with no string sounding; Knock lets every stroke land on it too
def share(x, lo, hi):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    F = np.fft.rfftfreq(len(x), 1 / S)
    return float(10 * np.log10(X[(F >= lo) & (F < hi)].sum() / X.sum() + 1e-12))


tap = play([(0.05, "on", 60, 110, 9)], 1.0)[:, 0]
soft = play([(0.05, "on", 60, 40, 9)], 1.0)[:, 0]
print("knock: peak %.3f, 80-240 Hz share %.1f dB, tail %.1f dB, soft knock %.1f dB lower" % (abs(tap).max(), share(tap[n(0.05) : n(0.45)], 80, 240), db(tap[n(0.6) : n(0.9)]) - db(tap[n(0.06) : n(0.2)]), db(tap[n(0.05) : n(0.3)]) - db(soft[n(0.05) : n(0.3)])))
assert abs(tap).max() > 0.02 and share(tap[n(0.05) : n(0.45)], 80, 240) > -1.5 and db(tap[n(0.6) : n(0.9)]) < db(tap[n(0.06) : n(0.2)]) - 30
assert 5 < db(tap[n(0.05) : n(0.3)]) - db(soft[n(0.05) : n(0.3)]) < 14
plain = play([(0.05, "on", 64, 70, 0)], 0.6)[:, 0]
landed = play([(0.05, "on", 64, 70, 0)], 0.6, knock=1.0)[:, 0]
body_gain = share(landed[n(0.05) : n(0.13)], 150, 240) - share(plain[n(0.05) : n(0.13)], 150, 240)
print("stroke with Knock 1.0: top-plate band %+.1f dB, above 1 kHz %+.2f dB" % (body_gain, db(landed[n(0.05) : n(0.3)]) + share(landed[n(0.05) : n(0.3)], 1000, 20000) - db(plain[n(0.05) : n(0.3)]) - share(plain[n(0.05) : n(0.3)], 1000, 20000)))
assert body_gain > 2
# 9. Bass weighs the wound strings and leaves the trebles alone
low_up = play([(0.05, "on", 45, 80, 0)], 0.8, bass=1.0)[:, 0]
low_mid = play([(0.05, "on", 45, 80, 0)], 0.8)[:, 0]
high_up = play([(0.05, "on", 70, 80, 0)], 0.8, bass=1.0)[:, 0]
high_mid = play([(0.05, "on", 70, 80, 0)], 0.8)[:, 0]
print("Bass 1.0: wound string %+.1f dB" % (db(low_up) - db(low_mid)))
assert 11 < db(low_up) - db(low_mid) < 13 and np.array_equal(high_up, high_mid)
# 10. Pluck moves the finger towards the middle of the string: the even partials go, the odd ones stay
near = play([(0.05, "on", 63, 80, 5)], 0.8)[:, 0]
middle = play([(0.05, "on", 63, 80, 5)], 0.8, pluck=0.8)[:, 0]
part = lambda x, k: band(x[n(0.08) : n(0.5)], hz(63) * k)
even = (part(middle, 2) - part(middle, 1)) - (part(near, 2) - part(near, 1))
odd = (part(middle, 3) - part(middle, 1)) - (part(near, 3) - part(near, 1))
print("Pluck 0.8: second partial %+.1f dB, third %+.1f dB re the first" % (even, odd))
assert even < -12 and abs(odd) < 2.5
# 11. Nail adds a tick at the stroke: more above 2.5 kHz in the first 30 ms, nothing later
bare = play([(0.05, "on", 63, 90, 5)], 0.8)[:, 0]
nailed = play([(0.05, "on", 63, 90, 5)], 0.8, nail=0.8)[:, 0]
top = lambda x, a, b: db(x[n(a) : n(b)]) + share(x[n(a) : n(b)], 2500, 9000)
print("Nail 0.8: above 2.5 kHz %+.1f dB in the first 30 ms, %+.2f dB from 150 ms on" % (top(nailed, 0.05, 0.08) - top(bare, 0.05, 0.08), top(nailed, 0.2, 0.6) - top(bare, 0.2, 0.6)))
assert top(nailed, 0.05, 0.08) - top(bare, 0.05, 0.08) > 2 and abs(top(nailed, 0.2, 0.6) - top(bare, 0.2, 0.6)) < 0.5
# 12. Ring: the instrument keeps the first partials of a stroke sounding. B2 on the A string, its octave B3
low = [(0.05, "on", 47, 100, 0)]
dry = play(low, 3.2)[:, 0]
rung = play(low, 3.2, ring=1.0)[:, 0]
long = play(low, 3.2, ring=1.0, linger=0.8)[:, 0]
octave = lambda x, a, b: band(x[n(a) : n(b)], hz(47) * 2)
fall = lambda x: (octave(x, 2.4, 3.0) - octave(x, 1.2, 1.8)) / 1.2
print("Ring 1.0: octave of B2 at 2.4-3.0 s %+.1f dB against no ring; falls %.1f dB/s (%.1f without, %.1f with Linger 0.8)" % (octave(rung, 2.4, 3.0) - octave(dry, 2.4, 3.0), fall(rung), fall(dry), fall(long)))
assert octave(rung, 2.4, 3.0) - octave(dry, 2.4, 3.0) > 10 and fall(rung) > -9 and fall(dry) < fall(rung) - 4 and fall(long) > fall(rung) + 1.5
assert abs(octave(rung, 0.07, 0.2) - octave(dry, 0.07, 0.2)) < 4.5  # the stroke itself is not changed much
# Linger alone changes nothing; letting the key go stills the ring; a new note on the string does not
assert np.array_equal(dry, play(low, 3.2, linger=0.8)[:, 0])
let_go = play(low + [(1.0, "off", 47, 0, 0)], 3.2, ring=1.0)[:, 0]
moved = play(low + [(1.0, "on", 48, 100, 0)], 3.2, ring=1.0)[:, 0]
moved_dry = play(low + [(1.0, "on", 48, 100, 0)], 3.2)[:, 0]
print("Ring: key let go %+.1f dB, string taken by C3 %+.1f dB (%+.1f without ring), each against the held note at 2.0-2.6 s" % (octave(let_go, 2.0, 2.6) - octave(rung, 2.0, 2.6), octave(moved, 2.0, 2.6) - octave(rung, 2.0, 2.6), octave(moved_dry, 2.0, 2.6) - octave(rung, 2.0, 2.6)))
assert octave(let_go, 2.0, 2.6) < octave(rung, 2.0, 2.6) - 30 and octave(moved, 2.0, 2.6) > octave(rung, 2.0, 2.6) - 6 and octave(moved_dry, 2.0, 2.6) < octave(moved, 2.0, 2.6) - 10
# the ring runs on at the pitch its string really has: at no time does it take away from the stroke's own fundamental
worst = 0.0
for m in (40, 45, 47, 51, 57, 63, 68, 70):
    a = play([(0.05, "on", m, 90, 0)], 2.4)[:, 0]
    b = play([(0.05, "on", m, 90, 0)], 2.4, ring=1.0)[:, 0]
    for t in (0.3, 0.6, 0.9, 1.2, 1.5, 1.8):
        worst = min(worst, band(b[n(t) : n(t + 0.3)], hz(m)) - band(a[n(t) : n(t + 0.3)], hz(m)))
print("Ring 1.0: the fundamental never falls under the plain stroke by more than %.1f dB" % -worst)
assert worst > -1.0
# Width also places the hiss of the nail with the struck string: high E to the right, low E to the left
hiss = lambda x: db(x[n(0.05) : n(0.08)]) + share(x[n(0.05) : n(0.08)], 2500, 9000)
top = play([(0.05, "on", 76, 100, 6)], 0.4, nail=1.0, width=1.0)
low = play([(0.05, "on", 40, 100, 1)], 0.4, nail=1.0, width=1.0)
print("Width 1.0: hiss right minus left, high E %+.1f dB, low E %+.1f dB" % (hiss(top[:, 1]) - hiss(top[:, 0]), hiss(low[:, 1]) - hiss(low[:, 0])))
assert hiss(top[:, 1]) - hiss(top[:, 0]) > 3 and hiss(low[:, 1]) - hiss(low[:, 0]) < -3
print("Cedar probe passed")
