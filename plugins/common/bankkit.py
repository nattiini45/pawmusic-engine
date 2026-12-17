"""Helpers shared by the bank builders: trim, tune, level, loop and write one PCM block with its zone table."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft as sfft
from scipy import signal

S = 48000
GUARD = 4
NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def read(path):
    """Mono float at 48 kHz."""
    x, s = sf.read(str(path), always_2d=True, dtype="float64")
    y = x.mean(axis=1)
    if s != S:
        y = signal.resample_poly(y, S, s)
    return y


def onset(y, part=0.03, lead=96):
    e = np.abs(y)
    return max(0, int(np.flatnonzero(e > part * e.max())[0]) - lead)


def highpass(y, hz, order=2):
    return signal.sosfilt(signal.butter(order, hz, btype="high", fs=S, output="sos"), y)


def pitch(y, midi, first=0.12, span=0.5):
    """Cents between the recording and equal temperament.

    Median over the clear partials among the first six; the first partial is skipped below 130 Hz,
    where a guitar or bass body pulls it."""
    f0 = 440 * 2 ** ((midi - 69) / 12)
    seg = y[int(first * S) : int((first + span) * S)]
    if len(seg) < 4096:
        return 0.0
    n = 1 << 19
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    F = np.fft.rfftfreq(n, 1 / S)
    found = []
    for k in range(1, 7):
        if k == 1 and f0 < 130:
            continue
        lo, hi = np.searchsorted(F, [k * f0 * 0.962, k * f0 * 1.04])
        if hi >= len(X) - 2:
            break
        j = lo + int(np.argmax(X[lo:hi]))
        if X[j] < 6 * np.median(X[lo:hi]) or j in (lo, hi - 1):
            continue
        a, b, c = np.log(X[j - 1 : j + 2] + 1e-12)
        f = (j + 0.5 * (a - c) / (a - 2 * b + c)) * S / n
        found.append((X[j], 1200 * np.log2(f / (k * f0))))
    if len(found) < 2:
        return float(found[0][1]) if found else 0.0
    found.sort(reverse=True)
    return float(np.median([c for _, c in found[:4]]))


def body(y, first=0.02, span=0.4):
    seg = y[int(first * S) : int((first + span) * S)]
    return float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0


def fade_out(y, seconds):
    n = min(len(y), int(seconds * S))
    y = y.copy()
    y[-n:] *= np.cos(np.linspace(0, np.pi / 2, n)) ** 2
    return y


def steady(y, start, end, window=0.4, limit=2.0):
    """Even out slow level drift from `start` on, so a loop over that stretch does not pump.

    The gain follows the inverse of a `window`-second RMS and stays within 1/limit..limit, which
    leaves vibrato and bow noise alone."""
    w = int(window * S)
    env = np.sqrt(np.convolve(y * y, np.ones(w) / w, mode="same")) + 1e-9
    a, b = int(start * S), min(len(y), int(end * S))
    gain = np.clip(np.median(env[a:b]) / env, 1 / limit, limit)
    lead = min(a, int(0.3 * S))
    mix = np.ones(len(y))
    mix[: a - lead] = 0
    mix[a - lead : a] = np.linspace(0, 1, lead)
    return y * (1 + mix * (gain - 1))


def hold(y, after, window=0.12, limit=12.0):
    """Keep the level a plucked string has `after` seconds in: undo its fall from there on.

    The attack is untouched and the join is seamless (gain 1 at `after`). The instrument then applies
    the fall it wants, so sustain becomes a control instead of a property of the recording."""
    w = int(window * S)
    env = np.sqrt(np.convolve(y * y, np.ones(w) / w, mode="same")) + 1e-9
    a = int(after * S)
    gain = np.clip(env[a] / env, 0.5, limit)
    gain[:a] = 1.0
    k = int(0.05 * S)
    gain = np.convolve(np.pad(gain, (k, k), mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    return y * gain


def voice(y, midi, cents, recipe, limit=20.0, first=0.5, span=2.0, cut=None):
    """Voice a sustained note: equalise it so that its partials follow `recipe` (dB re the first partial).

    The way a pipe is voiced: measures the steady partials, then filters the whole recording with a smooth
    zero-phase curve that carries each partial to its place. Lifts stay within limit dB, cuts within cut dB
    (taking away adds no noise, so it may go deeper), and above the
    last partial of the recipe the curve returns to nothing within an octave."""
    f0 = 440 * 2 ** ((midi - 69) / 12 + cents / 1200)
    seg = y[int(first * S) : int((first + span) * S)]
    n = 1 << 18
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    F = np.fft.rfftfreq(n, 1 / S)
    have = []
    for k in range(1, len(recipe) + 1):
        lo, hi = np.searchsorted(F, [k * f0 * 0.98, k * f0 * 1.02])
        have.append(20 * np.log10(X[lo:hi].max() + 1e-12))
    have = np.array(have) - have[0]
    gain = np.clip(np.array(recipe, float) - have, -(cut or limit), limit)
    gain[0] = 0.0
    size = sfft.next_fast_len(len(y))
    Y = sfft.rfft(y, size)
    f = sfft.rfftfreq(size, 1 / S)
    at = np.append(f0 * np.arange(1, len(recipe) + 1), 2 * f0 * len(recipe))
    curve = np.interp(np.log(np.maximum(f, 1.0)), np.log(at), np.append(gain, 0.0), left=0.0, right=0.0)
    return sfft.irfft(Y * 10 ** (curve / 20), size)[: len(y)], [round(float(g), 1) for g in gain]


def repitch(y, semitones):
    """The recording played `semitones` higher (lower if negative), the way a sampler would: shorter and higher."""
    n = sfft.next_fast_len(len(y))
    return signal.resample(np.pad(y, (0, n - len(y))), int(round(n / 2 ** (semitones / 12))))


def loop(y, start, end, cross):
    """Return y cut at `end` so that the last (end-start) frames repeat without a step.

    The closing `cross` frames are blended towards the material just before `start` (equal power)."""
    a, b, c = int(start * S), int(end * S), int(cross * S)
    assert c < a and b <= len(y) and b - a > 2 * c, (a, b, c, len(y))
    z = y[:b].copy()
    w = np.sin(np.linspace(0, np.pi / 2, c)) ** 2
    z[b - c : b] = z[b - c : b] * np.sqrt(1 - w) + y[a - c : a] * np.sqrt(w)
    return z, b - a


def best_loop(y, start, end, cross, search=0.08):
    """Nudge the loop end within `search` seconds so the join lines up with the start (largest correlation)."""
    a, c, n = int(start * S), int(cross * S), int(search * S)
    ref = y[a - c : a]
    best, at = -2.0, int(end * S)
    for b in range(int(end * S) - n, int(end * S) + n, 12):
        if b > len(y) or b - c < a + c:
            continue
        seg = y[b - c : b]
        r = float(np.dot(ref, seg) / (np.linalg.norm(ref) * np.linalg.norm(seg) + 1e-12))
        if r > best:
            best, at = r, b
    return at / S, best


class Bank:
    def __init__(self, name):
        self.name = name
        self.f = open(name + ".bin", "wb")
        self.f.write(np.zeros(GUARD, "<i2").tobytes())
        self.pos = GUARD
        self.rows = []
        self.manifest = []

    def add(self, y, key, layer, group, level, cents=0.0, loop=0, source=""):
        """y: float mono; level: linear factor the engine applies on playback (stored PCM is normalised)."""
        peak = float(np.abs(y).max())
        assert peak > 0 and np.isfinite(y).all(), source
        scale = 0.92 / peak
        pcm = np.rint(y * scale * 32767).astype("<i2")
        tail = pcm[len(pcm) - loop : len(pcm) - loop + GUARD] if loop else np.zeros(GUARD, "<i2")
        self.f.write(pcm.tobytes())
        self.f.write(tail.astype("<i2").tobytes())
        self.rows.append("{%d,%d,%d,%d,%d,%d,%.2ff,%.6ff}" % (self.pos, len(pcm), key, layer, group, loop, cents, level / scale * (32768 / 32767)))
        self.manifest.append(dict(source=source, key=key, layer=layer, group=group, frames=len(pcm), loop=loop, cents=round(cents, 2), gain_db=round(float(20 * np.log10(level / scale)), 2)))
        self.pos += len(pcm) + GUARD

    def close(self, notes=None):
        self.f.close()
        Path(self.name + ".h").write_text("static const Zone bank[]={" + ",".join(self.rows) + "};\n", encoding="utf-8")
        Path("sources.json").write_text(json.dumps(dict(zones=self.manifest, notes=notes or {}), indent=1), encoding="utf-8")
        print(self.name, len(self.rows), "zones", self.pos, "frames", round(self.pos * 2 / 1e6, 1), "MB")
