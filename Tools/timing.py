"""Musical time for PawMusic: tempo maps and pitch-preserving audio warping.

A song position is a beat. ``TempoMap`` turns beats into seconds and back, so
MIDI, beat-locked audio and anything else placed in beats share one formula.
The song still stores a single ``bpm``; the map takes a list of tempo steps so
the same conversion serves a multi-tempo song once the project model has one.

``warp`` moves audio along any monotone source->destination sample map without
changing its pitch. Each detected transient starts a slice that lands exactly
where the map puts it. The audio between transients is stretched with WSOLA
(waveform-similarity overlap-add) or, in ``slices`` mode, played as recorded
and cut or padded to fit.
"""

from __future__ import annotations

import bisect
import math
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import signal

TIMEBASES = ("seconds", "beats")
WARP_MODES = ("stretch", "slices")
DEFAULT_WARP_MODE = "stretch"
MIN_BPM = 1.0
MAX_BPM = 999.0

# WSOLA frame, hop and similarity search range in samples (48 kHz: 43 ms frame,
# 11 ms hop, +-12.5 ms search, which covers one period down to 40 Hz).
FRAME = 2048
HOP = 512
TOLERANCE = 600
# Audio after each transient is copied unstretched for this long.
ATTACK_S = 0.02
_MIN_LOOP = 64
# How much faster or slower than recorded audio can follow a tempo.
MAX_STRETCH = 4
# A slice starts this many samples ahead of its attack.
_PRE_ROLL = 16
# A slice cut short in slices mode fades out over this long to avoid a click.
SLICE_FADE_S = 0.004
# An average this far below the channels (-12 dB) has cancelled them.
CANCELLED = 0.25


def check_bpm(value: Any, what: str = "bpm") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{what} must be a finite number")
    bpm = float(value)
    if not MIN_BPM <= bpm <= MAX_BPM:
        raise ValueError(f"{what} must be between {MIN_BPM:g} and {MAX_BPM:g}")
    return bpm


class TempoMap:
    """Piecewise-constant tempo: ``steps`` is [(start_beat, bpm), ...] from beat 0."""

    def __init__(self, steps: Sequence[tuple[float, float]]):
        if not steps:
            raise ValueError("A tempo map needs at least one step")
        beats: list[float] = []
        bpms: list[float] = []
        for beat, bpm in steps:
            beat = float(beat)
            if not math.isfinite(beat) or (beats and beat <= beats[-1]):
                raise ValueError("Tempo steps must have finite, strictly increasing beats")
            beats.append(beat)
            bpms.append(check_bpm(bpm))
        if beats[0] != 0.0:
            raise ValueError("The first tempo step must start at beat 0")
        secs = [0.0]
        for i in range(1, len(beats)):
            secs.append(secs[-1] + (beats[i] - beats[i - 1]) * 60.0 / bpms[i - 1])
        self._beats, self._bpms, self._secs = beats, bpms, secs

    @classmethod
    def constant(cls, bpm: float) -> "TempoMap":
        return cls([(0.0, bpm)])

    @property
    def steps(self) -> list[tuple[float, float]]:
        return list(zip(self._beats, self._bpms))

    def tempo_at(self, beat: float) -> float:
        return self._bpms[max(0, bisect.bisect_right(self._beats, float(beat)) - 1)]

    def seconds_at(self, beat: float) -> float:
        i = max(0, bisect.bisect_right(self._beats, float(beat)) - 1)
        return self._secs[i] + (float(beat) - self._beats[i]) * 60.0 / self._bpms[i]

    def beat_at(self, seconds: float) -> float:
        i = max(0, bisect.bisect_right(self._secs, float(seconds)) - 1)
        return self._beats[i] + (float(seconds) - self._secs[i]) * self._bpms[i] / 60.0

    def step_beats_between(self, first: float, last: float) -> list[float]:
        return [b for b in self._beats if first < b < last]


def beat_locked_anchors(
    tempo: TempoMap,
    start_beat: float,
    source_frames: int,
    source_bpm: float,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Source and destination sample anchors for audio recorded at ``source_bpm``.

    Source sample n is beat ``start_beat + n / sample_rate * source_bpm / 60``.
    Its destination is that beat's time minus the clip start, in samples. One
    anchor sits at each tempo step inside the clip.
    """
    source_bpm = check_bpm(source_bpm, "source_bpm")
    end_beat = start_beat + source_frames / sample_rate * source_bpm / 60.0
    origin = tempo.seconds_at(start_beat)
    beats = [start_beat, *tempo.step_beats_between(start_beat, end_beat), end_beat]
    src = [(b - start_beat) * 60.0 / source_bpm * sample_rate for b in beats]
    dst = [(tempo.seconds_at(b) - origin) * sample_rate for b in beats]
    src[0], src[-1] = 0.0, float(source_frames)
    return np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)


def downmix(audio: np.ndarray) -> np.ndarray:
    """One channel to analyse: the average, or the loudest channel when the channels cancel each other."""
    x = np.asarray(audio)
    if x.ndim == 1:
        return x
    mono = x.mean(axis=1)
    power = np.square(x, dtype=np.float64).mean(axis=0)
    if np.square(mono, dtype=np.float64).mean() < CANCELLED**2 * power.mean():
        return x[:, int(np.argmax(power))]
    return mono


def transients(audio: np.ndarray, sample_rate: int) -> list[int]:
    """Sample positions where a sound starts, including one that cancels out in the channel average."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 2:
        return _onsets(x, sample_rate)
    mono = x.mean(axis=1)
    found = _onsets(mono, sample_rate)
    level = np.sqrt(np.square(x).mean(axis=1))
    reach, gap = int(0.01 * sample_rate) + 16, int(0.05 * sample_rate)
    for start in _onsets(level, sample_rate):
        cancelled = np.abs(mono[start : start + reach]).max() < CANCELLED * level[start : start + reach].max()
        if cancelled and all(abs(start - other) >= gap for other in found):
            found.append(start)
    return sorted(found)


def _onsets(mono: np.ndarray, sample_rate: int) -> list[int]:
    """The first loud sample of each fast rise above the recent level."""
    n = len(mono)
    hop = 128
    if not n:
        return []
    frames = -(-n // hop)
    # The last block is padded with silence, so a sound in it counts too.
    power = np.square(np.pad(mono, (0, frames * hop - n))).reshape(frames, hop).mean(axis=1)
    level = 10.0 * np.log10(power + 1e-12)
    ceiling = float(level.max())
    if ceiling < -70.0:
        return []
    look = max(1, int(round(0.01 * sample_rate / hop)))
    gap = int(round(0.05 * sample_rate / hop))
    found: list[int] = []
    last = -gap
    for i in range(frames):
        before = level[max(0, i - look) : i]
        floor = float(before.max()) if len(before) else -120.0
        if level[i] < max(-60.0, ceiling - 50.0) or level[i] - floor < 9.0 or i - last < gap:
            continue
        lo = max(0, (i - 1) * hop)
        hi = min(n, (i + 1) * hop + int(0.01 * sample_rate))
        peak = float(np.abs(mono[lo:hi]).max())
        if peak <= 0.0:
            continue
        first = lo + int(np.flatnonzero(np.abs(mono[lo:hi]) >= 0.25 * peak)[0])
        if found and first <= found[-1]:
            continue
        found.append(first)
        last = i
    return found


def _hann(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def _fit_slice(seg: np.ndarray, length: int, sample_rate: int) -> np.ndarray:
    """Play a slice as recorded: cut it with a short fade or pad it with silence."""
    out = np.zeros((length, seg.shape[1]), dtype=np.float64)
    keep = min(length, len(seg))
    out[:keep] = seg[:keep]
    if keep < len(seg):
        # Never longer than the last quarter, so a very short slice keeps its attack.
        fade = max(1, min(keep // 4, int(round(SLICE_FADE_S * sample_rate))))
        out[keep - fade : keep] *= np.linspace(1.0, 0.0, fade, endpoint=False)[:, None]
    return out


def _extend_short(seg: np.ndarray, length: int) -> np.ndarray:
    """Lengthen a short slice by repeating its last period, ending on its own last samples."""
    n = len(seg)
    mono = downmix(seg)
    window = n // 2
    tail = mono[-window:]
    lags = np.arange(16, n - window + 1)
    earlier = [mono[n - window - lag : n - lag] for lag in lags]
    scores = [float(tail @ part) / (float(np.linalg.norm(part)) + 1e-12) for part in earlier]
    period = int(lags[int(np.argmax(scores))])
    out = np.empty((length, seg.shape[1]), dtype=np.float64)
    out[:n] = seg
    for at in range(n, length, period):
        out[at : at + period] = out[at - period : at][: length - at]
    # Short, so a phase mismatch there is a blip rather than a hole, and never over the copied slice.
    join = min(128, n, length - n)
    ramp = np.linspace(0.0, 1.0, join + 1)[1:, None]
    out[-join:] = out[-join:] * (1.0 - ramp) + seg[-join:] * ramp
    return out


def _splice(seg: np.ndarray, length: int, sample_rate: int) -> np.ndarray:
    """Shorten a slice by one short crossfade from its head into its tail, where the two agree best."""
    skip = len(seg) - length
    join = min(128, length // 2)
    mono = downmix(seg)
    first = min(int(round(ATTACK_S * sample_rate)), length - join)
    places = range(first, length - join + 1, 16)
    scores = []
    for at in places:
        head, tail = mono[at : at + join], mono[at + skip : at + skip + join]
        scores.append(float(head @ tail) / (float(np.linalg.norm(head) * np.linalg.norm(tail)) + 1e-12))
    at = places[int(np.argmax(scores))]
    ramp = np.linspace(0.0, 1.0, join)[:, None]
    out = np.empty((length, seg.shape[1]), dtype=np.float64)
    out[:at] = seg[:at]
    out[at : at + join] = seg[at : at + join] * (1.0 - ramp) + seg[at + skip : at + skip + join] * ramp
    out[at + join :] = seg[at + skip + join :]
    return out


def _wsola(seg: np.ndarray, length: int, sample_rate: int) -> np.ndarray:
    """Stretch one transient-free slice to ``length`` samples at its original pitch.

    The first and last frames are copied in place, so the slice starts and ends
    on its own source samples and neighbouring slices join without a step.
    """
    n = len(seg)
    if length == n:
        return seg.astype(np.float64, copy=True)
    if length > n >= _MIN_LOOP and n <= 2 * FRAME:
        # A short slice has too few places to read frames from, and padding it would leave a gap.
        return _extend_short(seg, length)
    if _MIN_LOOP <= length < n and length <= 2 * FRAME:
        # Cutting would step at the end, and frames pinned to both ends can cancel each other.
        return _splice(seg, length, sample_rate)
    if n < FRAME or length < FRAME:
        return _fit_slice(seg, length, sample_rate)
    mono = downmix(seg)
    attack = max(0, min(int(round(ATTACK_S * sample_rate)), n - FRAME, length - FRAME))
    last = length - FRAME
    window = _hann(FRAME)
    out = np.zeros((length, seg.shape[1]), dtype=np.float64)
    weight = np.zeros(length, dtype=np.float64)
    prev_a = prev_o = 0
    k = 0
    while True:
        o = min(k * HOP, last)
        if o == last:
            ideal = float(n - FRAME)
        elif o <= attack:
            ideal = float(o)
        else:
            ideal = attack + (o - attack) * (n - FRAME - attack) / max(1, last - attack)
        ideal_i = int(round(min(max(ideal, 0.0), n - FRAME)))
        if k == 0 or o == last or o <= attack:
            a = ideal_i
        else:
            natural = min(prev_a + (o - prev_o), n - FRAME)
            lo = max(0, ideal_i - TOLERANCE)
            hi = min(n - FRAME, ideal_i + TOLERANCE)
            target = mono[natural : natural + FRAME].copy()
            if o + FRAME > last:
                # Where the frame reaches the pinned last one, line up with that too.
                shared = o + FRAME - last
                blend = np.linspace(0.0, 1.0, shared)
                target[-shared:] = target[-shared:] * (1.0 - blend) + mono[n - FRAME : n - FRAME + shared] * blend
            template = target * window
            score = signal.correlate(mono[lo : hi + FRAME], template, mode="valid", method="fft")
            a = lo + int(np.argmax(score)) if np.any(score) else ideal_i
        w = window.copy()
        if k == 0:
            w[: FRAME // 2] = 1.0
        if o == last:
            w[FRAME // 2 :] = 1.0
        out[o : o + FRAME] += seg[a : a + FRAME] * w[:, None]
        weight[o : o + FRAME] += w
        if o == last:
            break
        prev_a, prev_o = a, o
        k += 1
    covered = weight > 1e-9
    out[covered] /= weight[covered][:, None]
    return out


def warp(
    audio: np.ndarray,
    src_anchors: Iterable[float],
    dst_anchors: Iterable[float],
    sample_rate: int,
    mode: str = DEFAULT_WARP_MODE,
) -> np.ndarray:
    """Move ``audio`` along a piecewise-linear source->destination sample map.

    Anchors run from (0, 0) to (len(audio), output length). The pitch does not
    change and every transient lands at its mapped position.
    """
    if mode not in WARP_MODES:
        raise ValueError(f"warp_mode must be one of {WARP_MODES}")
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        return warp(x[:, None], src_anchors, dst_anchors, sample_rate, mode)[:, 0]
    src = np.asarray(list(src_anchors), dtype=np.float64)
    dst = np.asarray(list(dst_anchors), dtype=np.float64)
    if len(src) < 2 or len(src) != len(dst) or src[0] != 0.0 or dst[0] != 0.0 or src[-1] != len(x):
        raise ValueError("Warp anchors must run from (0, 0) to the end of the audio")
    if np.any(np.diff(src) <= 0) or np.any(np.diff(dst) <= 0):
        raise ValueError("Warp anchors must increase")
    was, now = np.diff(src), np.diff(dst)
    # One sample of slack for anchors that were rounded.
    if np.any(now > MAX_STRETCH * was + 1) or np.any(was > MAX_STRETCH * now + 1):
        raise ValueError(
            f"Audio can follow a tempo at most {MAX_STRETCH} times faster or slower than it was recorded; "
            "change the tempo or the track's source_bpm"
        )
    length = int(round(dst[-1]))
    if length == len(x) and np.array_equal(src, dst):
        return x.copy()
    attacks = transients(x, sample_rate)
    # Each cut ahead of an attack, with the attack it belongs to.
    run_ups = {max(0, a - _PRE_ROLL): a for a in attacks}
    # An anchor inside an attack is no place to cut: the map already places the attack.
    anchors = (int(round(s)) for s in src[1:-1])
    anchors = (c for c in anchors if not any(-_PRE_ROLL < c - a <= _PRE_ROLL for a in attacks))
    bounds = sorted({0, len(x), *run_ups, *anchors})
    place = lambda sample: min(length - 1, int(round(float(np.interp(sample, src, dst)))))
    # A take can open on an attack, which has only the samples before it to give up.
    starts, marks = [max(0, run_ups[0] - place(run_ups[0])) if 0 in run_ups else 0], [0]
    for b in bounds[1:]:
        # The attack lands where the map puts it; the run-up before it is not squeezed.
        ahead = run_ups.get(b, b) - b
        mark = (place(b + ahead) if ahead else int(round(float(np.interp(b, src, dst))))) - ahead
        marks.append(min(length, max(marks[-1], mark)))
        # Where the output has no room for all of the run-up, the source gives up as much of it.
        starts.append(b + max(0, min(ahead, marks[-1] - mark)))
    marks[-1] = length
    out = np.zeros((length, x.shape[1]), dtype=np.float64)
    for s0, s1, d0, d1 in zip(starts, bounds[1:], marks, marks[1:]):
        if d1 <= d0:
            continue
        seg = x[s0:s1].astype(np.float64)
        out[d0:d1] = _fit_slice(seg, d1 - d0, sample_rate) if mode == "slices" else _wsola(seg, d1 - d0, sample_rate)
    return np.ascontiguousarray(out, dtype=np.float32)
