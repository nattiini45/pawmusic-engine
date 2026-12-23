"""The sample instruments play music of their own: a short piece each, checked note by note.

First the shared sample reader (plugins/common/paw.hpp), compiled with g++ the way the instruments are and read
on synthetic banks: a read on the bank's own frames is exact, nothing folds back into the audible band at a
44.1 kHz host or an octave up, the passband stays flat, a short loop plays as its own repetition, a one-shot
ends where it always did and a glide through the bank's rate keeps its level. `instruments.py reader` runs
only that part, which needs no installed instrument.

Cedar picks a travelling pattern over four chords with knocks on the body, Willow sings a slurred and
tongued phrase on each of its bodies and wavers by the wheel, Walnut walks a bass line, Maple bows a
four-part cadence. Every sounded pitch is found at its place, the joins behave, a repeat is identical,
and the four together stay finite through the room and the hall.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mido
import numpy as np
from scipy import signal

HARNESS = r"""
#include "paw.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
// BANK START LEN LOOP AT STEP0 STEP1 FRAMES OUT: one zone of a raw int16 bank read with a step gliding from STEP0 to
// STEP1, float32 to the file OUT (a file opened binary: a text-mode stdout on Windows would rewrite the bytes)
int main(int, char** argv) {
  std::FILE* f = std::fopen(argv[1], "rb");
  std::vector<int16_t> bank;
  for (int16_t v; std::fread(&v, 2, 1, f) == 1;) bank.push_back(v);
  std::fclose(f);
  const paw::Zone z{std::atoi(argv[2]), std::atoi(argv[3]), 60, 0, 0, std::atoi(argv[4]), 0.f, 1.f};
  const double s0 = std::atof(argv[6]), s1 = std::atof(argv[7]);
  const long n = std::atol(argv[8]);
  paw::Tap tap;
  tap.open(bank.data(), z, std::atof(argv[5]));
  std::vector<float> out(n);
  for (long i = 0; i < n; i++) out[i] = tap.live() ? tap.read(s0 * std::pow(s1 / s0, double(i) / n)) : -2.f;
  std::FILE* o = std::fopen(argv[9], "wb");
  std::fwrite(out.data(), 4, out.size(), o);
  std::fclose(o);
}
"""


def reader():
    gxx = shutil.which("g++")
    assert gxx, "the reader checks need g++ (the compiler the instruments are built with)"
    rate, N = 48000, 1 << 16
    win = signal.windows.kaiser(N, 24)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "tap.cpp").write_text(HARNESS, encoding="utf-8")
        common = Path(__file__).resolve().parents[1] / "plugins" / "common"
        subprocess.run([gxx, "-std=c++17", "-O2", "-I", str(common), "tap.cpp", "-o", "tap"], cwd=tmp, check=True, timeout=300)

        def read(frames, loop=0, at=0.0, step=1.0, end=None, n=8192 + N):
            # laid out as bankkit writes a bank: guard frames before and after the zone, the loop's start after a loop
            tail = frames[len(frames) - loop :][:4] if loop else np.zeros(4)
            np.concatenate([np.zeros(4), frames, tail]).astype("<i2").tofile(tmp / "bank.raw")
            cmd = [str(tmp / "tap"), str(tmp / "bank.raw"), "4", str(len(frames)), str(loop), repr(at), repr(step), repr(end or step), str(n), str(tmp / "out.raw")]
            subprocess.run(cmd, check=True, timeout=300)
            y = np.fromfile(tmp / "out.raw", np.float32)
            assert len(y) == n, (len(y), n)
            return y

        def sine(f, seconds=14):
            return np.rint(16384 * np.sin(2 * np.pi * f * np.arange(int(seconds * rate)) / rate))

        def heard(y, sr, f):
            """gain at f (dB re the -6 dBFS input) and the strongest other component from 20 Hz to 20 kHz (dB re f;
            re the input when f is over the output's Nyquist and should be gone)."""
            seg = y[8192 : 8192 + N].astype(np.float64) * win
            X = 20 * np.log10(np.abs(np.fft.rfft(seg)) / (win.sum() / 2) + 1e-30)
            G = np.fft.rfftfreq(N, 1 / sr)
            tt = np.arange(N) / sr
            g = 20 * np.log10(np.hypot(seg @ np.cos(2 * np.pi * f * tt), seg @ np.sin(2 * np.pi * f * tt)) / (win.sum() / 2) / 0.5) if f < sr / 2 else 0.0
            other = (G > 20) & (G < 20000) & (np.abs(G - f) > 60)
            return float(g), float(X[other].max() - (g - 6.0206))

        rng = np.random.default_rng(7)
        noise = rng.integers(-32768, 32768, 48000).astype(np.float64)
        y = read(noise, at=100.0, step=1.0, n=40000)
        assert np.array_equal(y, (noise[100:40100] / 32768).astype(np.float32)), "a read on the bank's own frames is not exact"
        host = rate / 44100
        gains = {f: heard(read(sine(f), step=host), 44100, f) for f in (1000, 5000, 9000, 12000, 15000, 18000)}
        octave = heard(read(sine(15000), step=2.0), rate, 30000)[1]
        print("reader at 44.1 kHz: gain %s dB, worst fold %.1f dBc; 15 kHz an octave up leaves %.1f dB in the audible band" % ({f: round(g, 2) for f, (g, _) in gains.items()}, max(o for _, o in gains.values()), octave))
        assert all(o < -90 for _, o in gains.values()), "partials fold back into the audible band at a 44.1 kHz host"
        assert octave < -85, "a partial taken over the output's Nyquist folds back"
        assert all(abs(g) < 0.05 for g, _ in gains.values()), "the passband is not flat at a 44.1 kHz host"
        # the check must be able to fail: a tone an octave up is there at its own place
        assert heard(read(sine(5000), step=2.0), rate, 10000)[0] > -0.05, "the fold check cannot see a tone that stays"
        # a 9-frame loop after 36 frames of attack plays exactly as that attack and the loop written out
        attack, cycle = rng.integers(-20000, 20000, 36), rng.integers(-20000, 20000, 9)
        short = read(np.concatenate([attack, cycle]).astype(np.float64), loop=9, step=2.5, n=4000)
        long = read(np.concatenate([attack, np.tile(cycle, 2000)]).astype(np.float64), step=2.5, n=4000)
        print("reader short loop: largest difference from the loop written out %.2e" % np.abs(short - long).max())
        assert np.abs(short - long).max() < 1e-6, "a short loop does not play as its own repetition"
        # a one-shot stops where it always did: the read that finds fewer than two frames left returns silence and ends it
        for at, step in ((0.0, 1.0), (0.25, 1.37), (3.5, 3.9)):
            alive = int(np.count_nonzero(read(noise[:5000], at=at, step=step, n=6000) != -2))
            assert alive == int(np.ceil((5000 - 2 - at) / step)) + 1, (at, step, alive)
        # a glide through the bank's rate (into the widened kernel and back) keeps the level of a 1 kHz tone
        up = read(sine(1000, 4), step=0.8, end=1.25, n=120000)[2000:-2000].astype(np.float64)
        level = np.abs(signal.hilbert(up))[10000:-10000]
        print("reader glide 0.8 to 1.25: level within %.4f dB" % (20 * np.log10(level.max() / level.min())))
        assert 20 * np.log10(level.max() / level.min()) < 0.01, "the level jumps in a glide"


if sys.argv[1:] == ["reader"]:
    reader()
    print("PASS reader")
    sys.exit(0)
reader()

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import perform

S = perform.S
hz = lambda m: 440.0 * 2 ** ((m - 69) / 12)
db = lambda v: float(10 * np.log10(np.mean(np.square(v)) + 1e-14))
F = np.fft.rfftfreq(1 << 16, 1 / S)


def partial(y, t, m, span=0.17):
    """dB of the first partial of pitch m in the `span` seconds after t."""
    seg = y[max(0, int((t + 0.012) * S)) : max(1, int((t + 0.012 + span) * S))]
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << 16)) / (len(seg) / 4)
    a, b = np.searchsorted(F, [hz(m) * 2 ** (-0.4 / 12), hz(m) * 2 ** (0.4 / 12)])
    return float(20 * np.log10(X[a:b].max() + 1e-12))


def cents(y, a, b, m):
    seg = y[int(a * S) : int(b * S)]
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << 17))
    G = np.fft.rfftfreq(1 << 17, 1 / S)
    lo, hi = np.searchsorted(G, [hz(m) * 0.94, hz(m) * 1.06])
    return float(1200 * np.log2(G[lo + int(np.argmax(X[lo:hi]))] / hz(m)))


def on(t, key, vel=80, ch=0):
    return mido.Message("note_on", note=key, velocity=vel, channel=ch, time=t)


def off(t, key, ch=0):
    return mido.Message("note_off", note=key, channel=ch, time=t)


prints = {}
# ---- Cedar: Am - C - G - E, thumb on the wound strings, fingers above, a knock before each bar
beat = 60 / 108
chords = [(45, 2, [(57, 4), (60, 5), (64, 6)]), (48, 2, [(55, 4), (60, 5), (64, 6)]), (43, 1, [(55, 4), (59, 5), (62, 5)]), (40, 1, [(56, 4), (59, 5), (64, 6)])]
msgs, struck = [], []
for bar, (root, rs, top) in enumerate(chords):
    t0 = 0.1 + bar * 4 * beat
    msgs.append(on(t0 - 0.09, 60, 40, 9))
    for step in range(8):
        t = t0 + step * beat / 2
        key, ch = (root, rs) if step % 4 == 0 else ((root + 7, rs + 1) if step % 4 == 2 else top[(step // 2 + step) % 3])
        msgs.append(on(t, key, 60 + 8 * (step % 4 == 0), ch))
        struck.append((t, key))
cedar = perform.play("Cedar", msgs, 0.1 + 16 * beat + 2.5, dict(perform.preset("instruments", "Fireside")["params"]), perform.where("Cedar"))
y = cedar.mean(axis=1)


def sounds(y, t, k):
    """A struck note stands out of its neighbourhood: 6 dB over the bands a semitone and a half to either side.
    Low notes are read over a longer stretch, so that the neighbours can be told apart at all."""
    span = max(0.17, 40 / hz(k))
    a = partial(y, t, k, span)
    return a > -50 and a > max(partial(y, t, k - 1.5, span), partial(y, t, k + 1.5, span)) + 6


silent = lambda pairs: [(round(t, 2), k) for t, k in pairs if not sounds(y, t, k)]
miss = silent(struck)
# the check must be able to fail: a key that was never struck reads as missing
ghosts = [(t, 66) for t, _ in struck[:4]]
assert len(silent(ghosts)) == len(ghosts), "the stroke check cannot see a missing note"
print("Cedar: %d strokes, missing %s, peak %.2f" % (len(struck), miss, np.abs(cedar).max()))
assert not miss and 0.02 < np.abs(cedar).max() < 0.95
again = perform.play("Cedar", msgs, 0.1 + 16 * beat + 2.5, dict(perform.preset("instruments", "Fireside")["params"]), perform.where("Cedar"))
assert np.array_equal(cedar, again), "a repeated print differs"


# controller 74 sets the nail stroke by stroke: flesh only at 0, the nail as set at 64, twice the nail at 127
def brush(cc):
    m = [mido.Message("control_change", control=74, value=cc, time=0.0), on(0.1, 64, 100, 5)]
    z = perform.play("Cedar", m, 0.5, dict(perform.preset("instruments", "Fireside")["params"], nail=0.8, knock=0.0), perform.where("Cedar")).mean(axis=1)
    seg = z[int(0.098 * S) : int(0.13 * S)]
    Z = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    G = np.fft.rfftfreq(len(seg), 1 / S)
    return float(10 * np.log10(np.sum(Z[(G > 2400) & (G < 5500)] ** 2) + 1e-12))


levels = [brush(c) for c in (0, 64, 127)]
print("Cedar nail by controller 74 at 0 / 64 / 127: %.1f / %.1f / %.1f dB" % tuple(levels))
assert levels[0] + 2 < levels[1] < levels[2] - 2
# the ring of the instrument (preset Afterglow) on the same piece: the octave of the low E of the last bar is
# kept through the bar and is let go when the keys of the chord are (note-offs at the end of the bar)
def band_db(v, a, b, m):
    seg = v[int(a * S) : int(b * S)]
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << 16)) / (len(seg) / 4)
    lo, hi = np.searchsorted(F, [hz(m) * 2 ** (-0.4 / 12), hz(m) * 2 ** (0.4 / 12)])
    return float(20 * np.log10(X[lo:hi].max() + 1e-12))


t3 = 0.1 + 3 * 4 * beat
end = t3 + 4 * beat
lets_go = [off(end, k, c) for k, c in ((40, 1), (47, 2), (56, 4), (59, 5), (64, 6))]
glow = dict(perform.preset("instruments", "Afterglow")["params"])
glowing = lambda m, **change: perform.play("Cedar", m, 0.1 + 16 * beat + 2.5, dict(glow, **change), perform.where("Cedar")).mean(axis=1)
let, kept, plain = glowing(msgs + lets_go), glowing(msgs), glowing(msgs + lets_go, ring=0.0)
late = lambda v: band_db(v, t3 + 2.6 * beat, t3 + 3.9 * beat, 52)
after = lambda v: band_db(v, end + 0.5, end + 1.1, 52)
print("Cedar ring: octave of the low E late in its bar %+.1f dB against no ring; after the keys are let go %.1f dB under that, with the keys kept %.1f dB" % (late(let) - late(plain), late(let) - after(let), late(kept) - after(kept)))
assert late(let) > late(plain) + 8, "the ring does not keep the octave"
assert after(let) < late(let) - 25, "the ring is not let go with the keys"
# the check must be able to fail: with the keys never let go the ring is still there
assert after(kept) > after(let) + 15, "the letting-go check cannot see a ring that stays"
prints["Cedar"] = cedar
# ---- Willow: a phrase in D with two slurs, a tongued repeat and a held note that wavers by the wheel
tune = [(0.1, 74, "t"), (0.6, 76, "s"), (1.1, 78, "s"), (1.7, 78, "t"), (2.2, 81, "t"), (2.7, 79, "s"), (3.2, 74, "t")]
for body in (0.0, 1.0, 2.0):
    msgs = [mido.Message("control_change", control=11, value=100, time=0.0)]
    for i, (t, key, how) in enumerate(tune):
        end = tune[i + 1][0] if i + 1 < len(tune) else 5.2
        msgs.append(on(t, key, 84))
        msgs.append(off(end + 0.03 if i + 1 < len(tune) and tune[i + 1][2] == "s" else end - 0.09, key))
    msgs += [mido.Message("pitchwheel", pitch=int(820 * np.sin(2 * np.pi * 5.5 * t)), time=3.9 + t) for t in np.arange(0, 1.0, 0.01)]
    params = dict(perform.preset("instruments", "Breath")["params"], body=body)
    w = perform.play("Willow", msgs, 5.8, params, perform.where("Willow"))
    y = w.mean(axis=1)
    bad = [(key, round(cents(y, t + 0.2, t + 0.45, key), 1)) for t, key, _ in tune if abs(cents(y, t + 0.2, t + 0.45, key)) > 12]
    # the check must be able to fail: the tune read a semitone too high is wrong everywhere
    assert all(abs(cents(y, t + 0.2, t + 0.45, key + 1)) > 12 for t, key, _ in tune), "the pitch check cannot see a wrong note"
    dips = {how: [] for how in "st"}
    for i in range(1, len(tune)):
        t = tune[i][0]
        dips[tune[i][2]].append(db(y[int((t - 0.06) * S) : int((t - 0.01) * S)]) - db(y[int((t - 0.4) * S) : int((t - 0.15) * S)]))
    track = [cents(y, t, t + 0.045, 74) for t in np.arange(4.0, 4.8, 0.01)]
    waver = float(np.std(track) * 1.414)
    print("Willow body %d: pitch misses %s, level before a slur %+.1f dB, before a tongued note %+.1f dB, wheel waver +-%.1f cents" % (body, bad, max(dips["s"]), max(dips["t"]), waver))
    assert not bad and min(dips["s"]) > -5 and max(dips["t"]) < -8 and 10 < waver < 26
    prints["Willow"] = w
# ---- Walnut: a walking line in G
walk = [31, 35, 38, 40, 43, 40, 38, 35]
msgs = [mido.Message("control_change", control=11, value=110, time=0.0)]
for i, key in enumerate(walk):
    msgs += [on(0.1 + i * 0.5, key, 90), off(0.1 + i * 0.5 + 0.46, key)]
walnut = perform.play("Walnut", msgs, 5.5, dict(perform.preset("instruments", "Ground")["params"]), perform.where("Walnut"))
y = walnut.mean(axis=1)
bad = [(key, round(cents(y, 0.1 + i * 0.5 + 0.1, 0.1 + i * 0.5 + 0.42, key), 1)) for i, key in enumerate(walk) if abs(cents(y, 0.1 + i * 0.5 + 0.1, 0.1 + i * 0.5 + 0.42, key)) > 14]
print("Walnut: pitch misses %s, peak %.2f" % (bad, np.abs(walnut).max()))
assert not bad and 0.02 < np.abs(walnut).max() < 0.95
prints["Walnut"] = walnut
# ---- Maple: D - G - A - D in four parts, one section per channel (2 basses, 3 celli, 4 violas, 5 violins)
cadence = [(38, 57, 66, 74), (43, 59, 67, 74), (45, 57, 64, 73), (38, 57, 66, 74)]
msgs = []
for i, chord in enumerate(cadence):
    for ch, key in zip((1, 2, 3, 4), chord):
        msgs += [on(0.1 + i * 1.6, key, 80, ch), off(0.1 + i * 1.6 + 1.5, key, ch)]
maple = perform.play("Maple", msgs, 0.1 + 4 * 1.6 + 2.0, {}, perform.where("Maple"))
y = maple.mean(axis=1)
bad = [(key, round(cents(y, 0.1 + i * 1.6 + 0.6, 0.1 + i * 1.6 + 1.4, key), 1)) for i, chord in enumerate(cadence) for key in chord if abs(cents(y, 0.1 + i * 1.6 + 0.6, 0.1 + i * 1.6 + 1.4, key)) > 16]
print("Maple: pitch misses %s, peak %.2f" % (bad, np.abs(maple).max()))
assert not bad and 0.02 < np.abs(maple).max() < 0.95
prints["Maple"] = maple
# ---- together through the two returns
n = min(len(v) for v in prints.values())
dry = sum(v[:n] for v in prints.values()) * 0.5
wet = perform.chain("Hearth", dry) * 0.2 + perform.chain("Longhall", dry) * 0.25
mix = dry + wet
print("ensemble: peak %.2f, returns %.1f dB under the players" % (np.abs(mix).max(), db(wet) - db(dry)))
assert np.isfinite(mix).all() and np.abs(mix).max() < 1.0 and db(wet) < db(dry) - 6
print("PASS instruments")
