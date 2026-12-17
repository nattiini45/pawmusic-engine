"""Probe a real VST on unrelated MIDI; a displaced key must leave no decaying copy."""

import sys
from pathlib import Path

import mido
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
import perform  # ty: ignore[import-not-found]


def check(name, key, other):
    binary = Path(sys.argv[1])
    assert binary.is_file() and perform.instrument(name, binary).name == name
    s = perform.S
    msg = mido.Message

    def play(rows, controls=()):
        events: list = list(controls)
        for start, k, v, duration in rows:
            events += [msg("note_on", note=k, velocity=v, time=start),
                       msg("note_off", note=k, time=start + duration)]
        x = perform.play(name, events, 3.2, dict(level=.72, tone=.9, release=.23), binary)
        assert np.array_equal(x[:, 0], x[:, 1]) and not x[-2400:].any() and np.max(abs(x)) < .99
        return x[:, 0]

    repeat = [(i * .62, key, 100, .55) for i in range(5)]
    a = play(repeat)
    assert np.array_equal(a, play(repeat)) and np.max(abs(a)) > .025
    hits = [a[round(s * t):round(s * t) + 18000] for t, *_ in repeat]
    assert len({h.tobytes() for h in hits}) == 4 and np.array_equal(hits[0], hits[4])
    held = [(0, key, 106, 2.3)]
    single = [(.8, other, 88, 1.95)]
    both = play(held + single)
    assert np.array_equal(both[s:], play(single)[s:]) and not np.array_equal(both, play(held))
    plain = play(held)
    bend = play(held, [msg("pitchwheel", pitch=8180, time=.66)])
    muted = play(held, [msg("control_change", control=74, value=118, time=.28)])
    assert np.linalg.norm(muted[s:]) < np.linalg.norm(plain[s:]) * .02
    freq = np.fft.rfftfreq(262144, 1/s)

    def pitch(x):
        seg = x[s:s*2]
        spec = np.abs(np.fft.rfft(seg * np.hanning(s), 262144))
        f = 440 * 2 ** ((key - 69) / 12)
        lo, hi = np.searchsorted(freq, (.90 * f, 1.17 * f))
        assert spec[lo:hi].max() > .02 * spec.max()
        return 1200 * np.log2(freq[lo + spec[lo:hi].argmax()] / f)

    p, b = pitch(plain), pitch(bend)
    print(name, "cents", round(p, 2), round(b, 2), "round robins 4; replacement null; CC74; reload")
    assert abs(p) < 30 and abs(b - p - 200) < 25 and abs(pitch(bend)) > 30
