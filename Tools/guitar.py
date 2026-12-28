import json
from pathlib import Path

import mido
import numpy as np
import rack
import soundfile as sf
from layout import plugin
from plugin_host import load_plugin
from scipy import ndimage, signal

S = 48000


def n(t):
    return round(t * S)


def scale(d):
    return 10 ** (d / 20)


def db(x):
    return float(10 * np.log10(1e-14 + np.mean(x * x)))


import space


def roll(x, hz, kind, o=2, s=S):
    return signal.sosfilt(signal.butter(o, hz, fs=s, output="sos", btype=kind), x)


def eq(x, f, g, q):
    a = 10 ** (g / 40)
    w = 2 * np.pi * f / S
    k = np.sin(w) / 2 / q
    b = -2 * np.cos(w)
    return signal.lfilter([1 + k * a, b, 1 - k * a], [1 + k / a, b, 1 - k / a], x)


def cabinet(x, which):
    freq = [
        0,
        58,
        95,
        142,
        255,
        360,
        485,
        640,
        880,
        1130,
        1360,
        1680,
        1920,
        2250,
        2480,
        2860,
        3190,
        3470,
        3750,
        4060,
        4470,
        4750,
        5060,
        5500,
        5920,
        6510,
        7200,
        8300,
        11000,
        24000,
    ]
    g = np.array(
        [
            -50,
            -19,
            0,
            -1,
            -6,
            -5,
            -5,
            -7,
            -5,
            -6,
            -2,
            -4,
            -1,
            -2,
            -6,
            -1,
            -3,
            1,
            -1,
            1,
            -4,
            -5,
            -11,
            -13,
            -23,
            -19,
            -25,
            -33,
            -48,
            -80,
        ],
        float,
    )
    # Tilt off axis on the outside guitars. Leave the existing SG midrange on the lead.
    if which in ("Left", "Right"):
        g += np.interp(
            freq,
            [0, 160, 360, 760, 1480, 2200, 3200, 4700, 7100],
            [-2, 1, -1, 0.3, 1, 0.4, -1.3, -4.5, -5],
        )
    if which in ("Octave", "HighL", "HighR"):
        g += np.interp(freq, [0, 350, 2300, 4200, 6400], [-4, -0.5, 0.9, -3, -5])
    if which in ("Right", "HighR"):
        g += np.interp(
            freq,
            [0, 240, 615, 1200, 2330, 3450, 5600],
            [0, 0.6, -1, 0.8, -1.6, 1.4, -2.4],
        )
    h = signal.minimum_phase(signal.firwin2(2049, freq, scale(g * 2), fs=S))
    y = signal.fftconvolve(x, h)[: len(x)]
    return roll(y, 82 if which in ("Left", "Right") else 135, "high")


def drive(name, takes, meta):
    def take(key):
        return takes[key]

    N = len(takes["Voice"])
    rhythm = name in ["Left", "Right"]
    high = name.startswith("High")
    center = not rhythm and not high
    if center:
        di = take(name)
        rows = meta[name]
    else:
        di = (
            take(name + "0")
            + 0.88 * take(name + "1")
            + (0.70 * take(name + "2") if rhythm else 0)
        ) * 0.72
        rows = meta[name + "0"]
    # Tame the initial hit, extend ring-out. Low strings go into one amp per hand, not one amp per note.
    x = roll(di, 93 if rhythm else 122, "high")
    pre = eq(x, 940, 3.8 if center else 2.45, 0.89)
    pre += 0.32 * roll(x, 1750, "high", 1)
    comp = np.sqrt(
        np.clip(ndimage.uniform_filter1d(pre.astype(float) ** 2, n(0.071)), 0, None)
        + 0.0001
    )
    pre *= np.clip((0.056 / comp) ** 0.52, 0.62, 2.1)
    # Overdrive into a hot head: asymmetric boost, remove flub between stages, compress slightly with supply sag.
    z = signal.resample_poly(pre.astype("f"), 4, 1)
    z = roll(z, 10600, "low", 1, S * 4)
    z = np.tanh(z * (24 if center else 19) + 0.135) - np.tanh(0.135)
    z = roll(z, 225 if rhythm else 185, "high", 1, S * 4)
    z = roll(z, 7200, "low", 1, S * 4)
    z = np.tanh(2.94 * z - 0.26) + np.tanh(0.26)
    z = roll(z, 78, "high", 1, S * 4)
    z = roll(z, 9650, "low", 1, S * 4)
    z = np.tanh(z * 2.39 + 0.08) - np.tanh(0.08)
    z = signal.resample_poly(z, 1, 4)
    z = cabinet(z, name)
    z = eq(z, 3750, -1.75, 0.97)
    z = eq(z, 1650, 1.0, 1.2)
    # Release the upper octave pairs before a semitone clash rather than freezing through a passing tone.
    env = np.zeros(N)
    for i, (a, k, d, v, bend) in enumerate(rows):
        off = a + d
        rel = 0.04 if center else 0.072
        if high:
            for b, key, *_ in meta["Voice"]:
                if a + 0.14 < b < off - 0.09 and (key - k) % 12 in (1, 2, 10, 11):
                    off = b - 0.012
                    rel = 0.012
                    break
        if i == len(rows) - 1:
            rel = 0.145
        m = n(off + rel) - n(a)
        t = np.arange(m) / S
        curve = (0.89 + 0.11 * np.minimum(1, t / 0.045)) * np.clip(
            (off - a + rel - t) / rel, 0, 1
        ) ** 2
        if i == len(rows) - 1:
            curve *= np.clip((off - a + rel - t) / 0.52, 0, 1) ** 1.4
        env[n(a) : n(a) + m] = np.maximum(env[n(a) : n(a) + m], curve)
    z = np.tanh(z * 0.86) * env
    active = env > 0.02
    if not np.any(active) or db(z[active]) < -90:
        raise ValueError("empty guitar: " + name)
    return z * scale(-22 - db(z[active]))


def solo(x, hot=True):
    x = roll(x, 115, "high")
    pre = eq(x, 910, 3.8, 1.1)
    pre = pre + 0.63 * roll(x, 1770, "high", 1)
    # Three preamp nonlinearities, asymmetric and AC coupled, with a pick parallel.
    z = signal.resample_poly(pre, 4, 1)
    z = roll(z, 10600, "low", 1, S * 4)
    z = np.tanh(z * (14 if hot else 8.5) + 0.185) - np.tanh(0.185)
    z = roll(z, 225, "high", 1, S * 4)
    z = roll(z, 7800, "low", 1, S * 4)
    z = np.tanh(2.15 * z - 0.24) + np.tanh(0.24)
    z = roll(z, 78, "high", 1, S * 4)
    z = np.tanh(z * (1.79 if hot else 1.31))
    z = signal.resample_poly(z, 1, 4)
    z += np.tanh(roll(x, 2150, "high") * 10) * 0.51
    # Minimum-phase closed cabinet, close mic cone edge
    freq = [
        0,
        58,
        95,
        142,
        255,
        360,
        485,
        640,
        880,
        1130,
        1360,
        1680,
        1920,
        2250,
        2480,
        2860,
        3190,
        3470,
        3750,
        4060,
        4470,
        4750,
        5060,
        5500,
        5920,
        6510,
        7200,
        8300,
        11000,
        24000,
    ]
    g = np.array(
        [
            -50,
            -19,
            0,
            -1,
            -6,
            -5,
            -5,
            -7,
            -5,
            -6,
            -2,
            -4,
            -1,
            -2,
            -6,
            -1,
            -3,
            1,
            -1,
            1,
            -4,
            -5,
            -11,
            -13,
            -23,
            -19,
            -25,
            -33,
            -48,
            -80,
        ],
        float,
    )
    h = signal.minimum_phase(signal.firwin2(2049, freq, scale(g * 2), fs=S))
    y = signal.fftconvolve(z, h)[: len(z)]
    y = roll(y, 98, "high")
    y = eq(y, 3660, 1.2, 0.98)
    return np.tanh(y * 0.95)


def room(y, bpm=95):
    r = np.zeros_like(y)
    rng = np.random.default_rng(59)
    for i in [0, 1]:
        mono = roll(roll(y[:, i], 340, "high"), 4300, "low")
        tt = np.arange(n(1.38)) / S
        ir = rng.normal(size=len(tt)) * np.exp(-tt * 5.7)
        ir[: n(0.031)] = 0
        ir /= np.linalg.norm(ir)
        r[:, i] = 0.065 * signal.fftconvolve(mono, ir)[: len(y)]
    mono = roll(roll(y.mean(1), 330, "high"), 4250, "low")
    for sec, l, rgt in [
        (0.021, 0.055, 0.012),
        (0.036, 0.012, 0.057),
        (45 / bpm, 0.127, 0.046),
        (60 / bpm, 0.031, 0.107),
        (90 / bpm, 0.043, 0.027),
    ]:
        delay = n(sec)
        r[delay:] += mono[:-delay, None] * [l, rgt]
    return r


settings = {
    "Iron": {
        "Voice": (0, 0),
        "Octave": (-4.2, 0),
        "Left": (-3.3, -0.84),
        "Right": (-3.3, 0.84),
    },
    "Furnace": {
        "Voice": (0, 0),
        "Octave": (-3, 0),
        "Left": (-1.85, -0.94),
        "Right": (-1.85, 0.94),
        "HighL": (-5.4, -0.54),
        "HighR": (-5.4, 0.54),
    },
}


def perform(notes, seed=62841):
    rng = np.random.default_rng(seed)
    layers = {}
    meta = {}

    # One monophonic pickup per string. Simulate independent hands before a shared amp on each take.
    def event(label, a, k, d, v, cents=0, bend=0, vibrato=0, fall=0):
        m = layers.setdefault(label, [])
        base = k - bend
        meta.setdefault(label, []).append(
            [float(a), int(k), float(d), int(v), int(bend)]
        )
        m.extend(
            [
                mido.Message("note_on", time=a, note=int(base), velocity=int(v)),
                mido.Message("note_off", time=a + d, note=int(base)),
            ]
        )
        speed = rng.uniform(4.9, 5.75)
        start = rng.uniform(0.195, 0.32)
        for dt in np.arange(0, d, 0.004 if vibrato or bend else 0.02):
            p = cents / 100 + (0.043 if v > 108 else 0.025) * np.exp(-dt * 13)
            if bend:
                p += bend * np.interp(
                    dt, [0, 0.035, 0.097, 0.154, 0.201], [0, 0.04, 0.68, 1.016, 0.99]
                )
            u = max(0, dt - start)
            p += (
                vibrato
                * min(1, u / 0.23)
                * (
                    (-0.27 if bend == 2 else 0.37)
                    - 0.59
                    * np.cos(2 * np.pi * u * (speed + 0.3 * u) + 0.25 * np.sin(14 * u))
                )
            )
            if fall:
                p -= fall * np.clip((dt - d + 0.094) / 0.094, 0, 1) ** 2
            m.append(
                mido.Message(
                    "pitchwheel",
                    pitch=int(np.clip(round(4096 * p), -8175, 8175)),
                    time=a + dt - 0.0005,
                )
            )

    end = 0
    for start, key, dur, vel, root, bend in notes:
        if not (
            start >= 0.05
            and start >= end + 0.025
            and 51 <= key <= 85
            and 37 <= root <= 68
            and dur >= 0.15
            and 1 <= vel <= 127
            and bend in (0, 1, 2)
        ):
            raise ValueError("Invalid pitch, timing or velocity")
        end = start + dur
        event("Voice", start, key, dur, vel, 0, bend, 0.28 if dur > 0.47 else 0)
        event(
            "Octave",
            start + 0.012,
            key - 12,
            dur - 0.009,
            max(1, vel - 7),
            -3,
            bend,
            0.16 if dur > 0.47 else 0,
        )
        for side, hand in enumerate(("Left", "Right")):
            for j, delta in enumerate((0, 7, 12)):
                event(
                    hand + str(j),
                    start
                    + (0.008 if side else -0.006)
                    + 0.005 * j
                    + rng.uniform(-0.002, 0.002),
                    root + delta,
                    dur - 0.042,
                    max(1, vel - 2 * j),
                    3 * side - 2,
                )
            for j, delta in enumerate((-12, 0)):
                event(
                    ("HighR" if side else "HighL") + str(j),
                    start + (0.012 if side else -0.009) + 0.005 * j,
                    key + delta,
                    dur - 0.04,
                    max(1, vel - 12),
                    4 - side * 8,
                    bend,
                    0.13,
                )
    if not layers:
        raise ValueError("no notes")
    return layers, meta, end


def print_lead(notes, folder, stack="Furnace", effect="Orbit", bpm=95, seed=62841):
    """Independent SG performances; return aligned floats, not a mastered mix."""
    layers, meta, end = perform(notes, seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    length = end + 1
    N = n(length)
    takes = {}
    p = load_plugin(str(plugin("Flint")))
    p.bite = 0.055
    p.stops = 0.14
    p.level = 0.8
    for name, msg in layers.items():
        msg.sort(key=lambda m: m.time)
        x = p(msg, duration=length, sample_rate=S, num_channels=2, buffer_size=256)[0]
        if not np.isfinite(x).all() or db(x) < -80:
            raise ValueError(name)
        takes[name] = np.pad(x, (0, max(0, N - len(x))))[:N]
        sf.write(folder / (name + ".wav"), takes[name], S, "FLOAT")
    dry = (
        sum(
            drive(k, takes, meta)[:, None] * scale(g) * np.sqrt([1.0 - pan, 1.0 + pan])
            for k, (g, pan) in settings[stack].items()
        )
        * 0.5854637362839533
    )
    # Only the pre-amp mono top line goes into the second space.
    wet, actual = space.render(effect, np.pad(takes["Voice"], (0, n(8))))
    wet *= scale({"Orbit": -4.8, "Halo": -4.3}[effect])
    dry = np.pad(dry, ((0, n(8)), (0, 0)))
    parts = {"Stack": dry, "Room": room(dry, bpm), "Return": wet}
    for name, x in parts.items():
        sf.write(folder / (name + ".wav"), x, S, "FLOAT")
    (folder / "performance.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                stack=stack,
                effect=effect,
                bpm=bpm,
                actual=actual,
                notes=notes,
                voices=meta,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    return parts


def probe(work):
    notes = [[0.20, 72, 0.72, 103, 48, 0], [1.04, 74, 1.12, 112, 43, 2]]
    for stack, effect in [("Iron", "Halo"), ("Furnace", "Orbit")]:
        folder = work / stack
        parts = print_lead(notes, folder, stack, effect)
        dry = parts["Stack"]
        wet = parts["Return"]
        z = sum(parts.values())
        print(stack, effect, db(dry), db(wet), abs(z).max())
        if not (
            all(np.isfinite(v).all() and db(v) > -80 for v in parts.values())
            and np.max(abs(wet[-n(0.2) :])) < 0.001
        ):
            raise RuntimeError(f"The guitar stack {stack} printed a silent, broken or ringing layer.")
        if np.max(abs((z - wet) - (dry + parts["Room"]))) >= 1e-6:
            raise RuntimeError(f"The guitar layers of {stack} do not add up to the mix.")
        cfg = folder / "session.mmp"
        rack.session({k: folder / (k + ".wav") for k in parts}, cfg, len(z) / S)
        q = rack.bounce(cfg, folder / "bounce.wav")[: len(z)]
        if abs(q - z).max() >= 5e-5:
            raise RuntimeError(f"The LMMS export of {stack} differs from the direct render.")
        print("reload residual", abs(q - z).max())


if __name__ == "__main__":
    import sys

    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print_lead(folder=sys.argv[2], **job)
