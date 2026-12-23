"""Measure a candidate print against a reference recording of the same passage, on the same clock.

compare.py REFERENCE CANDIDATE OUT.json [--start S] [--seconds N] [--bpm B --downbeat D]

Both files are decoded to 48 kHz stereo and cut to the same stretch (start and length in seconds on the
reference clock; the candidate is expected to be aligned to it). Reports loudness, spectrum by third
octave, stereo (whole, three ranges and six bands), the pitch-by-time picture, attacks, the level contour
and what each file holds that the other lets go (a ringing string, a pad, a tail). These numbers rank
attempts. They do not say whether an instrument sounds like the one on the record: that is for ears.
"""

import argparse
import json
import re
from child_process import run_child
from pathlib import Path

import numpy as np
import resampling
import soundfile as sf
from scipy import ndimage, signal

S = 48000
NOTES = "C C# D Eb E F F# G Ab A Bb B".split()
BANDS = [(60, 250), (250, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]


def decode(path, start, seconds):
    x, s = sf.read(str(path), always_2d=True, dtype="float64")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = resampling.to_48k(x, s)
    a = int(round(start * S))
    b = len(x) if seconds is None else a + int(round(seconds * S))
    return x[a:b, :2]


def db(v):
    return 20 * np.log10(np.maximum(np.abs(v), 1e-12))


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def loudness(x):
    raw = ["-f", "f32le", "-ar", str(S), "-ac", "2"]
    r = run_child(["ffmpeg", "-nostdin", "-hide_banner", "-nostats", *raw, "-i", "-", "-af", "ebur128=peak=true", "-f", "null", "-"], input=x.astype("<f4").tobytes(), capture_output=True)
    full = r.stderr.decode(errors="ignore")
    if r.returncode or "Summary:" not in full:
        raise RuntimeError(f"ffmpeg ebur128 failed: {full[-300:]}")
    text = full.split("Summary:")[-1]

    def pick(k):
        match = re.search(k + r":\s+(-?[0-9.]+|-inf)\b", text)
        if not match:
            raise ValueError(f"Missing {k} in ffmpeg ebur128 output")
        # Use the same finite silence floor as the DAW's sample peak meter.
        return -240.0 if match[1] == "-inf" else float(match[1])

    lufs = pick("I")
    momentary = [float(v) for v in re.findall(r"\bM:\s*(-?[0-9.]+)", full)]
    short_term = [float(v) for v in re.findall(r"\bS:\s*(-?[0-9.]+)", full)]
    return dict(
        lufs=lufs,
        lra=pick("LRA"),
        true_peak=pick("Peak"),
        max_momentary=max(momentary) if momentary else lufs,
        max_short_term=max(short_term) if short_term else lufs,
    )


def thirds(x):
    mono = x.mean(axis=1)
    if len(mono) < 2:
        mono = np.pad(mono, (0, 2 - len(mono)))
    size = min(len(mono), 16384)
    f, p = signal.welch(mono, S, nperseg=size, noverlap=size // 2, nfft=16384)
    centres = 1000 * 2 ** (np.arange(-16, 13) / 3)  # 25 Hz .. 16 kHz
    out = []
    for c in centres:
        sel = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        out.append(10 * np.log10(p[sel].sum() * (f[1] - f[0]) + 1e-20))
    return centres, np.array(out)


def stereo(x):
    L, R = x[:, 0], x[:, 1]
    out = dict(right_minus_left_db=float(db(rms(R)) - db(rms(L))), correlation=float(np.corrcoef(L, R)[0, 1]), side_minus_mid_db=float(db(rms((L - R) / 2)) - db(rms((L + R) / 2))))
    for name, (lo, hi) in {"low": (40, 250), "mid": (250, 2000), "high": (2000, 12000)}.items():
        sos = signal.butter(4, [lo, hi], btype="band", fs=S, output="sos")
        l, r = signal.sosfiltfilt(sos, L), signal.sosfiltfilt(sos, R)
        out[name] = dict(right_minus_left_db=float(db(rms(r)) - db(rms(l))), correlation=float(np.corrcoef(l, r)[0, 1]))
    # six bands: where in the spectrum a difference in placement or width sits
    out["bands"] = []
    for lo, hi in BANDS:
        sos = signal.butter(4, [lo, hi], btype="band", fs=S, output="sos")
        l, r = signal.sosfiltfilt(sos, L), signal.sosfiltfilt(sos, R)
        out["bands"].append(dict(hz=[lo, hi], level_db=round(float(db(rms((l + r) / 2))), 1), right_minus_left_db=round(float(db(rms(r)) - db(rms(l))), 1), correlation=round(float(np.corrcoef(l, r)[0, 1]), 2)))
    return out


def held(x):
    """dB per semitone (MIDI 40-96) of what is held: a half-second median over time lets plucks drop out."""
    win, hop = 16384, 2048
    f, t, Z = signal.stft(x.mean(axis=1), S, window="hann", nperseg=win, noverlap=win - hop, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    m = 69 + 12 * np.log2(np.maximum(f, 1e-6) / 440)
    M = np.array([P[np.abs(m - k) < 0.5].sum(axis=0) for k in range(40, 97)])
    return 10 * np.log10(ndimage.median_filter(M, size=(1, int(round(0.5 * S / hop)) | 1), mode="nearest") + 1e-14), hop / S


def let_go(A, B, dt, top):
    """Stretches of a second or more where A holds a pitch 6 dB or more above B, strongest first."""
    loud = A > top - 45
    flag = (A - B >= 6) & loud
    total = float(np.sum(10 ** (A[loud] / 10)))
    rows = []
    for r in range(flag.shape[0]):
        edge = np.flatnonzero(np.diff(np.concatenate([[False], flag[r], [False]]).astype(int)))
        for a, b in zip(edge[::2], edge[1::2]):
            if (b - a) * dt >= 1.0:
                rows.append((float(np.sum(10 ** (A[r, a:b] / 10))), dict(note="%s%d" % (NOTES[(r + 40) % 12], (r + 40) // 12 - 1), from_s=round(a * dt, 2), to_s=round(b * dt, 2), level_db=round(float(A[r, a:b].mean() - top), 1), above_db=round(float((A[r, a:b] - B[r, a:b]).mean()), 1))))
    rows.sort(key=lambda q: -q[0])
    return dict(stretches=len(rows), share_of_held_db=round(10 * np.log10(sum(q[0] for q in rows) / total), 1) if rows else None, strongest=[q[1] for q in rows[:12]])


def pitch_time(x, step):
    """Log energy per semitone (MIDI 28-96) in frames of `step` seconds."""
    win, hop = 8192, 960
    f, t, Z = signal.stft(x.mean(axis=1), S, window="hann", nperseg=win, noverlap=win - hop, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    m = 69 + 12 * np.log2(np.maximum(f, 1e-6) / 440)
    rows = []
    for k in range(28, 97):
        sel = np.abs(m - k) < 0.5
        rows.append(P[sel].sum(axis=0) if sel.any() else np.zeros(P.shape[1]))
    M = np.array(rows)
    n = max(1, int(round(step * S / hop)))
    T = M.shape[1] // n
    M = M[:, : T * n].reshape(M.shape[0], T, n).mean(axis=2)
    return 10 * np.log10(M + 1e-12)


def flux(x):
    win, hop = 1024, 240
    f, t, Z = signal.stft(x.mean(axis=1), S, window="hann", nperseg=win, noverlap=win - hop, boundary=None, padded=False)
    mag = np.log1p(200 * np.abs(Z[(f > 80) & (f < 10000)]))
    o = np.maximum(0, np.diff(mag, axis=1)).sum(axis=0)
    return o, hop / S


def onsets(o, dt):
    thr = np.median(o) + 1.0 * np.std(o)
    pk, _ = signal.find_peaks(o, height=thr, distance=max(1, int(0.07 / dt)))
    return pk * dt


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20))


def compare(ref, cand, bpm=None, downbeat=0.0):
    n = min(len(ref), len(cand))
    ref, cand = ref[:n], cand[:n]
    out = {"seconds": n / S}
    out["loudness"] = dict(reference=loudness(ref), candidate=loudness(cand))
    c, a = thirds(ref)
    _, b = thirds(cand)
    d = (b - a) - np.median((b - a)[(c >= 60) & (c <= 6000)])
    out["spectrum"] = dict(centres_hz=[round(float(v), 1) for v in c], reference_db=[round(float(v), 1) for v in a], candidate_minus_reference_db=[round(float(v), 1) for v in d], mean_abs_db_60_to_6k=round(float(np.mean(np.abs(d[(c >= 60) & (c <= 6000)]))), 2), worst_band_hz=float(c[(c >= 60) & (c <= 6000)][np.argmax(np.abs(d[(c >= 60) & (c <= 6000)]))]), worst_db=round(float(d[(c >= 60) & (c <= 6000)][np.argmax(np.abs(d[(c >= 60) & (c <= 6000)]))]), 1))
    out["stereo"] = dict(reference=stereo(ref), candidate=stereo(cand))
    step = 60 / bpm / 4 if bpm else 0.1
    lead = downbeat % step if bpm else 0.0
    A, B = pitch_time(ref[int(lead * S) :], step), pitch_time(cand[int(lead * S) :], step)
    floor = np.percentile(A, 99.5) - 50
    A2, B2 = np.maximum(A, floor), np.maximum(B + (np.percentile(A, 99.5) - np.percentile(B, 99.5)), floor)
    keys = np.arange(28, 97)
    out["pitch_time"] = dict(step_s=step, correlation=round(corr(A2, B2), 4), low_28_47=round(corr(A2[keys < 48], B2[keys < 48]), 4), middle_48_71=round(corr(A2[(keys >= 48) & (keys < 72)], B2[(keys >= 48) & (keys < 72)]), 4), high_72_96=round(corr(A2[keys >= 72], B2[keys >= 72]), 4))
    # a reference against itself shifted by one step shows how low a wrong performance scores
    out["pitch_time"]["reference_shifted_one_step"] = round(corr(A2[:, 1:], A2[:, :-1]), 4)
    oa, dt = flux(ref)
    ob, _ = flux(cand)
    m = min(len(oa), len(ob))
    oa, ob = oa[:m], ob[:m]
    lags = np.arange(-int(0.08 / dt), int(0.08 / dt) + 1)
    cc = [corr(oa[max(0, -k) : m - max(0, k)], ob[max(0, k) : m - max(0, -k)]) for k in lags]
    ta, tb = onsets(oa, dt), onsets(ob, dt)
    hit = sum(1 for t in ta if len(tb) and np.min(np.abs(tb - t)) <= 0.03)
    back = sum(1 for t in tb if len(ta) and np.min(np.abs(ta - t)) <= 0.03)
    out["attacks"] = dict(envelope_correlation=round(max(cc), 4), best_lag_ms=round(float(lags[int(np.argmax(cc))] * dt * 1000), 1), reference_attacks=len(ta), candidate_attacks=len(tb), reference_found_within_30ms=hit, candidate_matching_within_30ms=back)
    w = int((60 / bpm if bpm else 0.5) * S)
    la = np.array([db(rms(ref[i : i + w])) for i in range(0, n - w, w)])
    lb = np.array([db(rms(cand[i : i + w])) for i in range(0, n - w, w)])
    lb = lb + (la.mean() - lb.mean())
    out["level_contour"] = dict(window_s=w / S, correlation=round(corr(la, lb), 4), rms_difference_db=round(float(np.sqrt(np.mean((la - lb) ** 2))), 2), reference_range_db=round(float(la.max() - la.min()), 1), candidate_range_db=round(float(lb.max() - lb.min()), 1))
    # what one file holds and the other lets go, at equal overall level; levels re the strongest held pitch of the reference
    HA, dt = held(ref)
    HB, _ = held(cand * (rms(ref) / max(rms(cand), 1e-12)))
    top = float(np.percentile(HA, 99.9))
    out["held"] = dict(reference_not_candidate=let_go(HA, HB, dt, top), candidate_not_reference=let_go(HB, HA, dt, top))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--bpm", type=float)
    ap.add_argument("--downbeat", type=float, default=0.0)
    args = ap.parse_args()
    res = compare(decode(args.reference, args.start, args.seconds), decode(args.candidate, 0.0, args.seconds), args.bpm, args.downbeat)
    res["reference"], res["candidate"] = args.reference.name, args.candidate.name
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    lo = res["loudness"]
    print("loudness LUFS ref %.1f cand %.1f | spectrum mean |d| %.2f dB, worst %+.1f dB at %.0f Hz" % (lo["reference"]["lufs"], lo["candidate"]["lufs"], res["spectrum"]["mean_abs_db_60_to_6k"], res["spectrum"]["worst_db"], res["spectrum"]["worst_band_hz"]))
    print("pitch-time", res["pitch_time"])
    print("attacks", res["attacks"])
    print("level contour", res["level_contour"])
    h = res["held"]
    print("held: the reference holds %d stretches the candidate lets go (%s dB of its held sound), the candidate %d the reference does not (%s dB)" % (h["reference_not_candidate"]["stretches"], h["reference_not_candidate"]["share_of_held_db"], h["candidate_not_reference"]["stretches"], h["candidate_not_reference"]["share_of_held_db"]))
    print("stereo by band, right minus left dB / correlation: ref", " ".join("%+.1f/%.2f" % (b["right_minus_left_db"], b["correlation"]) for b in res["stereo"]["reference"]["bands"]), "| cand", " ".join("%+.1f/%.2f" % (b["right_minus_left_db"], b["correlation"]) for b in res["stereo"]["candidate"]["bands"]))
    print("stereo ref", {k: round(v, 2) for k, v in res["stereo"]["reference"].items() if isinstance(v, float)}, "cand", {k: round(v, 2) for k, v in res["stereo"]["candidate"].items() if isinstance(v, float)})
