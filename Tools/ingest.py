"""Human intent ingest: mic capture, audio normalization, and offline YIN hum-to-MIDI."""

from __future__ import annotations

import argparse
import json
import math
import re
from child_process import run_child
from pathlib import Path
from typing import Any

import midi_ops
import numpy as np
import project
import resampling
import soundfile as sf
import timing
from scipy import ndimage, signal

S = 48000


STATS_LEAF = 1 << 20


def _audio_stats(path: Path) -> dict[str, Any]:
    with sf.SoundFile(str(path)) as f:
        sr, channels, frames = f.samplerate, f.channels, f.frames
        peak, seen = 0.0, 0
        for x in f.blocks(blocksize=1 << 16, dtype="float32", always_2d=True):
            peak = max(peak, float(np.max(np.abs(x))))
            seen += len(x)
        if seen != frames:
            raise RuntimeError(f"Imported take {path.name} could not be read back completely.")
        size = frames * channels
        rms = float(np.sqrt(_square_sum(f, 0, size) / size)) if size else 0.0
    return {
        "file": str(path),
        "sample_rate": sr,
        "channels": int(channels),
        "frames": int(frames),
        "duration_s": round(frames / sr, 4) if sr else 0.0,
        "peak_dbfs": round(float(20.0 * np.log10(max(peak, 1e-12))), 2),
        "rms_dbfs": round(float(20.0 * np.log10(max(rms, 1e-12))), 2),
        "sha256": project.file_sha256(path),
    }


def _square_sum(f: sf.SoundFile, lo: int, n: int) -> float:
    """Sum of squares of interleaved samples lo..lo+n, in the order np.sum of the whole take uses.

    NumPy sums a contiguous float64 array pairwise, halving at a multiple of 8;
    the same split down to leaves read from the file gives the same bits without
    holding the take in memory.
    """
    if n > STATS_LEAF:
        half = n // 2 - (n // 2) % 8
        return _square_sum(f, lo, half) + _square_sum(f, lo + half, n - half)
    first = lo // f.channels
    f.seek(first)
    x = f.read(-(-(lo + n) // f.channels) - first, dtype="float32", always_2d=True).reshape(-1)
    return np.add.reduce(np.square(x[lo - first * f.channels :][:n], dtype=np.float64))


def _new_take(root: Path, safe_name: str) -> Path:
    out = root / "takes" / f"{safe_name}.wav"
    project.resolve_song_asset(root, f"takes/{safe_name}.wav")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Take already exists: {out.name}. Choose a new name.")
    midi_ops.guard_output(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def import_audio(song_dir: Path, input_audio: Path, name: str, mono: bool = False) -> dict[str, Any]:
    root = Path(song_dir).resolve()
    project.load_song(root)
    src = Path(input_audio)
    if not src.is_file():
        raise FileNotFoundError(src)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "take"
    out = _new_take(root, safe_name)
    try:
        resampling.decode_48k(src, out, 1 if mono else 2)
    except RuntimeError as exc:
        raise RuntimeError(f"ffmpeg import failed: {exc}") from None
    return _audio_stats(out)


def list_dshow_devices() -> list[str]:
    cp = run_child(
        ["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    devices: list[str] = []
    for line in (cp.stderr or "").splitlines():
        if "(audio)" in line:
            m = re.search(r'"([^"]+)"', line)
            if m:
                devices.append(m.group(1))
    return devices


def record_mic(song_dir: Path, name: str, seconds: float, device: str) -> dict[str, Any]:
    root = Path(song_dir).resolve()
    project.load_song(root)
    if seconds <= 0:
        raise ValueError("seconds must be > 0")
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "mic_take"
    out = _new_take(root, safe_name)
    cp = run_child(
        [
            "ffmpeg",
            "-n",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "dshow",
            "-i",
            f"audio={device}",
            "-t",
            f"{float(seconds):.3f}",
            "-ar",
            str(S),
            "-ac",
            "1",
            "-c:a",
            "pcm_f32le",
            str(out),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if cp.returncode != 0:
        raise RuntimeError(f"ffmpeg record failed: {cp.stderr}")
    return _audio_stats(out)


def _yin_frame_hz(frame: np.ndarray, sr: int, min_hz: float, max_hz: float, thresh: float = 0.18) -> float | None:
    n = len(frame)
    tau_min = max(2, int(sr / max_hz))
    tau_max = min(n // 2, int(sr / min_hz))
    if tau_max <= tau_min + 2:
        return None
    w = n - tau_max
    if w <= 16:
        return None
    # Squared difference function via FFT cross-correlation
    x = frame.astype(np.float64)
    x = x - np.mean(x)
    x0 = x[:w]
    energy0 = float(np.dot(x0, x0))
    if energy0 < 1e-10:
        return None
    csum = np.concatenate([[0.0], np.cumsum(x * x)])
    energy_shift = csum[w : w + tau_max + 1] - csum[0 : tau_max + 1]
    fft_len = 1 << int(math.ceil(math.log2(2 * n)))
    r = np.fft.irfft(np.fft.rfft(x, fft_len) * np.conj(np.fft.rfft(x0, fft_len)), fft_len)[: tau_max + 1]
    diff = np.maximum(0.0, energy0 + energy_shift - 2.0 * r)

    # Cumulative mean normalized difference function
    cmndf = np.ones(tau_max + 1, dtype=np.float64)
    running = np.cumsum(diff[1:])
    taus = np.arange(1, tau_max + 1, dtype=np.float64)
    denom = np.where(running > 1e-12, running / taus, 1.0)
    cmndf[1:] = diff[1:] / denom

    sub = cmndf[tau_min : tau_max + 1]
    below = np.flatnonzero(sub < thresh)
    if len(below) > 0:
        idx = int(below[0]) + tau_min
        while idx + 1 <= tau_max and cmndf[idx + 1] < cmndf[idx]:
            idx += 1
    else:
        idx = int(np.argmin(sub)) + tau_min
        if cmndf[idx] > 0.35:
            return None

    # Parabolic interpolation around idx
    if 1 <= idx < tau_max:
        y0, y1, y2 = cmndf[idx - 1], cmndf[idx], cmndf[idx + 1]
        denom_p = 2.0 * (y0 - 2.0 * y1 + y2)
        if abs(denom_p) > 1e-12:
            shift = np.clip((y0 - y2) / denom_p, -0.5, 0.5)
            tau_est = idx + float(shift)
        else:
            tau_est = float(idx)
    else:
        tau_est = float(idx)

    return float(sr / tau_est) if tau_est > 0 else None


def hum_to_midi(
    input_wav: Path,
    output_mid: Path,
    bpm: float = 120.0,
    min_hz: float = 75.0,
    max_hz: float = 1100.0,
    min_note_s: float = 0.08,
    quantize_grid: float = 0.0,
) -> dict[str, Any]:
    if output_mid.exists() or output_mid.is_symlink():
        raise FileExistsError(f"MIDI already exists: {output_mid.name}. Choose a new name.")
    x, sr = sf.read(str(input_wav), always_2d=True, dtype="float32")
    mono = timing.downmix(x).astype(np.float64)
    mono = resampling.to_48k(mono, sr)
    sr = S

    # Gentle bandpass to focus vocal/hummed fundamental range
    sos = signal.butter(2, [max(40.0, min_hz * 0.75), min(sr * 0.45, max_hz * 2.5)], btype="bandpass", fs=sr, output="sos")
    filt = signal.sosfilt(sos, mono)

    win = 2048
    hop = 480  # 10 ms at 48 kHz
    dt = hop / sr
    if len(filt) < win:
        midi_ops.write_midi(midi_ops.MidiDocument(960, float(bpm), (4, 4), [], []), output_mid)
        return {"output": str(output_mid), "bpm": float(bpm), "note_count": 0, "pitches": [], "notes": []}

    frames_rms: list[float] = []
    frames_midi: list[float] = []
    for i in range(0, len(filt) - win + 1, hop):
        seg = filt[i : i + win]
        rms = float(np.sqrt(np.mean(seg * seg)))
        frames_rms.append(rms)
        hz = _yin_frame_hz(seg, sr, min_hz, max_hz) if rms > 1e-4 else None
        if hz is not None and min_hz <= hz <= max_hz:
            frames_midi.append(69.0 + 12.0 * math.log2(hz / 440.0))
        else:
            frames_midi.append(float("nan"))

    rms_arr = np.array(frames_rms, dtype=np.float64)
    midi_arr = np.array(frames_midi, dtype=np.float64)
    peak_rms = float(np.max(rms_arr)) if len(rms_arr) else 0.0
    if peak_rms < 1e-4:
        midi_ops.write_midi(midi_ops.MidiDocument(960, float(bpm), (4, 4), [], []), output_mid)
        return {"output": str(output_mid), "bpm": float(bpm), "note_count": 0, "pitches": [], "notes": []}

    active = (rms_arr > max(peak_rms * 0.12, 5e-4)) & np.isfinite(midi_arr)
    # Median filter voiced pitch track to kill 1-frame glitches
    valid_idx = np.flatnonzero(active)
    rounded = np.full(len(midi_arr), -1, dtype=int)
    if len(valid_idx) > 0:
        filled = np.interp(np.arange(len(midi_arr)), valid_idx, midi_arr[valid_idx])
        smooth = ndimage.median_filter(filled, size=5)
        rounded[active] = np.rint(smooth[active]).astype(int)

    # Segment contiguous runs of identical MIDI pitch
    segments: list[tuple[int, int, int, float]] = []
    i = 0
    while i < len(rounded):
        p = int(rounded[i])
        if p < 0:
            i += 1
            continue
        j = i + 1
        while j < len(rounded) and rounded[j] == p:
            j += 1
        dur_s = (j - i) * dt
        if dur_s >= min_note_s:
            mean_rms = float(np.mean(rms_arr[i:j]))
            segments.append((i, j, p, mean_rms))
        i = j

    beats_per_sec = float(bpm) / 60.0
    notes: list[midi_ops.Note] = []
    for a, b, p, seg_rms in segments:
        s_beat = a * dt * beats_per_sec
        d_beat = max(0.05, (b - a) * dt * beats_per_sec)
        if quantize_grid > 0:
            s_beat = round(s_beat / quantize_grid) * quantize_grid
            d_beat = max(quantize_grid, round(d_beat / quantize_grid) * quantize_grid)
        vel = int(np.clip(round(50 + 70 * (seg_rms / max(peak_rms, 1e-6))), 24, 120))
        notes.append(midi_ops.Note(start_beat=s_beat, dur_beat=d_beat, pitch=int(np.clip(p, 0, 127)), velocity=vel))

    midi_ops.write_midi(midi_ops.MidiDocument(960, float(bpm), (4, 4), notes, []), output_mid)
    return {
        "output": str(output_mid),
        "bpm": float(bpm),
        "note_count": len(notes),
        "pitches": [n.pitch for n in notes],
        "notes": [
            {
                "beat": round(n.start_beat, 4),
                "dur": round(n.dur_beat, 4),
                "pitch": n.pitch,
                "name": midi_ops.midi_note_name(n.pitch),
                "vel": n.velocity,
            }
            for n in notes
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PawMusic audio ingest & offline hum-to-MIDI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("import-audio")
    p.add_argument("song_dir", type=Path)
    p.add_argument("input_audio", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--mono", action="store_true")

    sub.add_parser("devices")

    p = sub.add_parser("record")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--seconds", type=float, required=True)
    p.add_argument("--device", required=True)

    p = sub.add_parser("hum-to-midi")
    p.add_argument("input_wav", type=Path)
    p.add_argument("output_mid", type=Path)
    p.add_argument("--bpm", type=float, default=120.0)
    p.add_argument("--min-hz", type=float, default=75.0)
    p.add_argument("--max-hz", type=float, default=1100.0)
    p.add_argument("--min-note-s", type=float, default=0.08)
    p.add_argument("--quantize", type=float, default=0.0)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "import-audio":
        print(json.dumps(import_audio(args.song_dir, args.input_audio, args.name, args.mono), indent=2))
    elif args.cmd == "devices":
        print(json.dumps({"devices": list_dshow_devices()}, indent=2))
    elif args.cmd == "record":
        print(json.dumps(record_mic(args.song_dir, args.name, args.seconds, args.device), indent=2))
    elif args.cmd == "hum-to-midi":
        print(
            json.dumps(
                hum_to_midi(
                    args.input_wav,
                    args.output_mid,
                    bpm=args.bpm,
                    min_hz=args.min_hz,
                    max_hz=args.max_hz,
                    min_note_s=args.min_note_s,
                    quantize_grid=args.quantize,
                ),
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
