"""Event-driven rhythm section. All offsets are seconds. No score or musical defaults."""

import re
from functools import lru_cache
from math import pi

import numpy as np
import soundfile as sf
from guitar import n, scale
from rack import D, S, vst
from scipy import ndimage, signal

tw = 2 * pi


def put(a, time, x, pan=0):
    i = n(time)
    l = min(len(x), len(a) - i)
    j = max(0, -i)
    if l > j:
        a[i + j : i + l] += x[j:l, None] * np.sqrt(np.array([1 - pan, 1 + pan], "f"))


def cut(a, low, hi=0, order=2):
    return signal.sosfilt(
        signal.butter(
            order,
            [low, hi] if hi else low,
            btype="bandpass" if hi else "high",
            fs=S,
            output="sos",
        ),
        a,
        axis=0,
    ).astype("f")


def shape(a, attack, rel):
    i = min(len(a), n(attack))
    j = min(len(a), n(rel))
    a[:i] *= np.sin(np.linspace(0, pi / 2, i)) ** 2
    a[-j:] *= np.cos(np.linspace(0, pi / 2, j)) ** 2
    return a


def clock(d):
    return np.arange(n(d), dtype="f") / S


def norm(x):
    return x / (np.std(x) + 1e-9)


def pitch(k):
    return 440 * 2 ** ((k - 69) / 12)


def bloom(send):
    reverb = vst(
        "HallReverb",
        dry_level=0,
        early_level=32,
        late_level=64,
        predelay_ms=35,
        decay_s=2.48,
        low_cut_hz=185,
        high_cut_hz=8400,
    )
    return cut(reverb(cut(send, 176).T.copy(), S).T, 164, 8100)


def palette(seconds, bpm, chugs=(), hits=(), bass=(), pulses=(), pads=(), seed=3350):
    N = n(seconds)
    T = 60 / bpm
    bar = 4 * T
    r = np.random.default_rng(seed)

    def blank():
        return np.zeros((N, 2), "f")

    # Direct pickups. Separate takes, slight intonation scatter, gate before and after the amp.
    src = next((D / "Electric").glob("EGuitarFSBS-direct*/*bridge*.sfz"))
    pool = {}
    for section in src.read_text(encoding="utf-8-sig").split("<group>")[1:]:
        if "pitch_keycenter=" not in section:
            continue
        root = int(re.search("pitch_keycenter=(\\d+)", section)[1])
        files = [
            src.parent / p.strip() for p in re.findall("sample=([^\\n]+)", section)
        ]
        pool[root] = files

    @lru_cache(60)
    def sample(f):
        a, s = sf.read(f, frames=4 * S, dtype="float32")
        if s != S:
            raise ValueError(f"The sample {Path(f).name} is not {S} Hz.")
        j = max(0, np.argmax(abs(a) > 0.048 * abs(a).max()) - 80)
        return a[j:] / np.std(a[j : j + 6000])

    rig = blank()
    lowend = blank()
    kick = blank()
    back = blank()
    metal = blank()
    bits = blank()
    halo = blank()

    def chug(t, k, d, open_, strength):
        for side in range(2):
            length = d * r.uniform(0.953, 1.035)
            a = np.zeros(n(length), "f")
            delay = (side * 2 - 1) * r.uniform(0.003, 0.009)
            for idx, semi in enumerate([0, 7, 12] if open_ else [0, 7]):
                key = k + semi
                nearest = min(pool, key=lambda key0: abs(key0 - key))
                choices = pool[nearest]
                f = choices[(side + 2 * int(r.integers(2))) % len(choices)]
                v = sample(f)
                rate = 2 ** ((key - nearest + r.uniform(-0.041, 0.041)) / 12)
                start = n(idx * 0.0045)
                a[start:] += (
                    np.interp(
                        np.arange(len(a) - start) * rate, np.arange(len(v)), v, right=0
                    )
                    * [1, 0.74 if open_ else 0.32, 0.42][idx]
                )
            u = np.arange(len(a)) / S
            if not open_:
                a *= np.exp(-u * 12)
                a += 0.38 * np.sin(tw * pitch(k) * u) * np.exp(-9 * u)
            a += 0.12 * cut(r.standard_normal(len(a)), 1600, 6500) * np.exp(-115 * u)
            a = shape(a, 0.0008, min(0.058, length * 0.23))
            rig[n(t + delay) : n(t + delay) + len(a), side] += strength * a

    def kit(t, kind, vol, pan=0):
        u = clock(0.86)
        w = r.standard_normal(len(u)).astype("f")
        noise = lambda l, h: norm(cut(w, l, h))
        if kind == "kick":
            sig = (
                np.sin(tw * (47 * u + 1.15 * (1 - np.exp(-68 * u))) + 0.17)
                * np.exp(-8 * u)
                + 0.25 * np.sin(tw * 99 * u) * np.exp(-27 * u)
                + 0.29 * noise(1950, 4800) * np.exp(-155 * u)
            )
            bus = kick
        elif kind == "snare":
            sig = (
                (
                    0.82 * np.sin(tw * (181 * u + 0.5 * (1 - np.exp(-68 * u))))
                    + 0.31 * np.sin(tw * 354 * u)
                )
                * np.exp(-18 * u)
                + 0.64 * noise(820, 10400) * np.exp(-15 * u)
                + 0.44
                * noise(1500, 4600)
                * (np.exp(-65 * abs(u - 0.013)) + np.exp(-92 * abs(u - 0.028)))
            )
            bus = back
        elif kind == "hat":
            sig = (noise(6700, 14700) + 0.34 * noise(4500, 7600)) * np.exp(
                -r.uniform(35, 65) * u
            )
            bus = metal
        elif kind == "open":
            sig = noise(5500, 13700) * np.exp(-10 * u)
            bus = metal
        else:
            sig = (noise(1150, 4000) + np.sin(tw * 860 * u)) * np.exp(-65 * u)
            bus = back
        put(bus, t, shape(sig, 0.00055, 0.04) * vol, pan)

    for t, key, d, ring, strength in chugs:
        if t < 0.01 or t + 1.04 * d + 0.01 > seconds or d < 0.05:
            raise ValueError("chug needs head and tail space")
        chug(t, key, d, ring, strength)
    for hit in hits:
        kit(*hit)
    for t, root, dur, intro in bass:
        u = clock(dur)
        key = root - 12 if root >= 42 else root
        f = pitch(key)
        p = tw * (u * f + 0.044 * (1 - np.exp(-47 * u)))
        v = (
            np.sin(p)
            + 0.27 * np.sin(2 * p)
            + 0.14 * np.sin(3 * p + 0.28 * np.sin(tw * 3 * u))
        )
        dirt = np.tanh(2.3 * v) - 0.93 * np.sin(p)
        v += dirt * (0.14 if intro else 0.41)
        v *= np.exp(-u * (0.76 if not intro else 1.15))
        v *= 1 - 0.62 * np.exp(-u * 19)
        put(lowend, t, shape(v, 0.007, min(0.06, dur * 0.32)) * (0.36 if intro else 1))
    for t, k, pan in pulses:
        f = pitch(k)
        u = clock(0.49)
        p = tw * f * u
        v = np.sin(p + (0.42 + 2.2 * np.exp(-29 * u)) * np.sin(2 * p)) + 0.19 * np.sin(
            p * 3.004
        )
        v *= np.exp(-u * (13))
        put(bits, t, shape(v, 0.002, 0.06) * r.uniform(0.61, 0.95), pan)
    for idx, (t, k, pan) in enumerate(pads):
        u = clock(bar + 0.55)
        f = pitch(k)
        p = tw * f * u
        v = sum(
            np.sin(p * h + np.sin(2 * u + idx) * 0.14 * h) / h**1.16
            for h in range(1, 11)
        )
        v *= 0.84 - 0.16 * np.cos(tw * u / T)
        put(halo, t, shape(v, 0.37, 0.64), pan)
    # Overdrive pre-emphasis, two nonlinear stages at 2x, then a short stereo cabinet response.
    raw = cut(rig, 68, 9500)
    hot = signal.resample_poly(raw, 2, 1, axis=0)
    hot = np.tanh(hot * 2.9 + 0.08) - np.tanh(0.08)
    hot = signal.sosfilt(
        signal.butter(1, 175, fs=96000, btype="high", output="sos"), hot, axis=0
    )
    hot = np.tanh(hot * 2.35)
    cab = signal.resample_poly(hot, 1, 2, axis=0).astype("f")
    cab = cut(cab, 82, 5900, 4)
    from classic_fx import PeakFilter

    for f, d, q in [
        (123, 3.8, 1.3),
        (410, -3.6, 0.72),
        (1470, 2.1, 1.6),
        (3200, -3.5, 2.4),
        (4520, -4, 2),
    ]:
        cab = PeakFilter(cutoff_frequency_hz=f, gain_db=d, q=q)(cab.T.copy(), S).T
    for j in range(2):
        h = np.zeros(n(0.022), "f")
        h[0] = 1
        for t, w in [
            (0.00024, 0.26),
            (0.00058, -0.18),
            (0.00117, 0.14),
            (0.0027, 0.13),
            (0.006, -0.08),
            (0.011, 0.05),
        ]:
            h[n(t * (1 + j * 0.071))] = w
        cab[:, j] = signal.fftconvolve(cab[:, j], h)[:N]
    return dict(
        amps=cab, kick=kick, snare=back, metal=metal, bass=lowend, fm=bits, pad=halo
    )


def tape(keys, starts, bpm):
    N = len(keys)
    T = 60 / bpm
    chops = np.zeros_like(keys)
    send = cut(keys, 370, 7000)
    for t in starts:
        if t < 0 or t + 0.7 > N / S:
            raise ValueError("short slice")
        a = send[n(t) : n(t + 0.7)].mean(1)
        rev = shape(a[::-1].copy(), 0.16, 0.025)
        put(chops, t + 4 * T - len(rev) / S, rev * 1.7, -0.4)
        for i in range(5):
            size = n(T / 8)
            v = shape(a[:size].copy(), 0.002, 0.02)
            put(
                chops,
                t + 4 * T - (i + 1) * T / 8,
                v * (1.12 - 0.14 * i),
                (-1) ** i * 0.62,
            )
    for div, v in [(3, 0.32), (6, 0.17), (9, 0.10)]:
        i = n(T * div / 4)
        chops[i:] += v * send[:-i, ::-1]
    return chops


def dynamics(parts):
    parts = {k: v.copy() for k, v in parts.items()}
    N = len(parts["kick"])

    def link(val, step):
        return np.interp(np.arange(N) / step, np.arange(len(val)), val).astype("f")[
            :, None
        ]

    def frames(x, size):
        return np.pad(x, ((0, -N % size), (0, 0))).reshape(-1, size * 2)

    key = ndimage.maximum_filter1d(np.max(abs(frames(parts["kick"], 240)), axis=1), 4)
    smooth = signal.lfilter([0.063], [1, -0.937], key)
    duck = link(smooth / max(1e-8, max(smooth)), 240)
    for name, amt in [
        ("pad", 0.5),
        ("bass", 0.38),
        ("bloom", 0.3),
        ("amps", 0.14),
        ("fm", 0.23),
    ]:
        if name in parts:
            parts[name] *= 1 - duck * amt
    z = sum(parts.values())
    power = 10 * np.log10(1e-14 + np.mean(frames(z, 960) ** 2, axis=1))
    gr = []
    v = 0
    for db0 in power:
        want = max(0, db0 + 18.5) * 0.49
        v += (want - v) * (0.51 if want > v else 0.101)
        gr.append(v)
    return {k: x * scale(-link(gr, 960)) for k, x in parts.items()}
