"""Headless 48 kHz stereo DAW engine for PawMusic.

Renders canonical ``song.json`` projects (MIDI + direct audio stems + parallel
returns + breakpoint automation + sidechain + loop seams) using pure DSP synths,
PawMusic VST3/SFZ instruments, and Pedalboard FX — with content-addressed track
caching, lock verification, 24-bit FLAC mastering, and render receipts.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess as sp
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import compare
import mido
import midi_ops
import numpy as np
import pedalboard
import project
import soundfile as sf
import vst_host
from scipy import signal

S = 48000
BLOCK = 64
FX_BLOCK = 64

BUILTIN_CHAINS: dict[str, list[dict[str, Any]]] = {
    "builtin:room": [
        {"fx": "HighpassFilter", "cutoff_frequency_hz": 160.0},
        {"fx": "Reverb", "room_size": 0.35, "damping": 0.65, "wet_level": 1.0, "dry_level": 0.0, "width": 0.85},
        {"fx": "LowpassFilter", "cutoff_frequency_hz": 9000.0},
    ],
    "builtin:hall": [
        {"fx": "HighpassFilter", "cutoff_frequency_hz": 140.0},
        {"fx": "Reverb", "room_size": 0.82, "damping": 0.45, "wet_level": 1.0, "dry_level": 0.0, "width": 1.0},
        {"fx": "LowpassFilter", "cutoff_frequency_hz": 8500.0},
    ],
    "builtin:plate": [
        {"fx": "HighpassFilter", "cutoff_frequency_hz": 180.0},
        {"fx": "Reverb", "room_size": 0.62, "damping": 0.30, "wet_level": 1.0, "dry_level": 0.0, "width": 1.0},
        {"fx": "LowpassFilter", "cutoff_frequency_hz": 10000.0},
    ],
}


def db_to_lin(db_val: float) -> float:
    return float(10.0 ** (float(db_val) / 20.0))


def peak_dbfs(x: np.ndarray) -> float:
    p = float(np.max(np.abs(x))) if x.size else 0.0
    return round(float(20.0 * np.log10(max(p, 1e-12))), 2)


def rms_dbfs(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
    return round(float(20.0 * np.log10(max(r, 1e-12))), 2)


def _midi_hz(pitch: float) -> float:
    return 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))


def _apply_fade(buf: np.ndarray, fade_in_s: float, fade_out_s: float) -> np.ndarray:
    n_in = min(len(buf), max(0, int(round(fade_in_s * S))))
    n_out = min(len(buf), max(0, int(round(fade_out_s * S))))
    if n_in > 1:
        ramp = (np.sin(np.linspace(0.0, math.pi * 0.5, n_in, dtype=np.float32)) ** 2)[:, None]
        buf[:n_in] *= ramp
    if n_out > 1:
        ramp = (np.cos(np.linspace(0.0, math.pi * 0.5, n_out, dtype=np.float32)) ** 2)[:, None]
        buf[-n_out:] *= ramp
    return buf


def _synth_drum_hit(pitch: int, vel: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + pitch)
    amp = (vel / 127.0) ** 1.3
    dur = 0.65 if pitch in (46, 49, 57) else 0.35
    u = np.arange(int(dur * S), dtype=np.float32) / S
    w = rng.standard_normal(len(u)).astype(np.float32)

    def bp(lo: float, hi: float) -> np.ndarray:
        sos = signal.butter(2, [lo, hi], btype="bandpass", fs=S, output="sos")
        y = signal.sosfilt(sos, w).astype(np.float32)
        return y / (float(np.std(y)) + 1e-6)

    if pitch in (35, 36):  # Kick
        sig = (
            np.sin(2.0 * np.pi * (48.0 * u + 1.25 * (1.0 - np.exp(-72.0 * u)))) * np.exp(-8.5 * u)
            + 0.25 * np.sin(2.0 * np.pi * 98.0 * u) * np.exp(-26.0 * u)
            + 0.20 * bp(1800, 4500) * np.exp(-140.0 * u)
        )
        pan = 0.0
    elif pitch in (38, 40):  # Snare
        sig = (
            0.75 * np.sin(2.0 * np.pi * (185.0 * u + 0.45 * (1.0 - np.exp(-65.0 * u)))) * np.exp(-18.0 * u)
            + 0.65 * bp(900, 9500) * np.exp(-15.0 * u)
        )
        pan = 0.05
    elif pitch == 39:  # Clap
        bursts = sum(np.exp(-90.0 * np.abs(u - t)) for t in (0.0, 0.011, 0.022, 0.036))
        sig = 0.7 * bp(1000, 6000) * bursts * np.exp(-12.0 * u)
        pan = -0.08
    elif pitch in (42, 44):  # Closed / pedal hat
        sig = bp(6200, 14500) * np.exp(-42.0 * u)
        pan = 0.22
    elif pitch in (46, 49, 57):  # Open hat / crash
        decay = 8.0 if pitch == 46 else 4.0
        sig = bp(4800, 14000) * np.exp(-decay * u)
        pan = -0.25 if pitch == 49 else 0.25
    else:  # Toms / perc
        f = _midi_hz(max(36, min(72, pitch))) * 1.4
        sig = np.sin(2.0 * np.pi * (f * u + 0.6 * (1.0 - np.exp(-40.0 * u)))) * np.exp(-12.0 * u)
        pan = ((pitch % 5) - 2) * 0.15

    sig = _apply_fade(sig.astype(np.float32)[:, None], 0.0005, 0.02)[:, 0] * amp * 0.65
    theta = (pan + 1.0) * (math.pi * 0.25)
    gains = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32) * math.sqrt(2.0)
    return sig[:, None] * gains[None, :]


def _karplus_strong(freq: float, n_samples: int, vel_norm: float, rng: np.random.Generator) -> np.ndarray:
    period = max(2, int(round(S / max(20.0, freq))))
    buf = rng.uniform(-1.0, 1.0, period).astype(np.float32)
    buf -= float(np.mean(buf))
    out = np.zeros(n_samples, dtype=np.float32)
    damp = 0.9965 - 0.0025 * min(1.0, freq / 900.0)
    idx = 0
    prev = 0.0
    for i in range(n_samples):
        cur = float(buf[idx])
        out[i] = cur
        nxt = damp * 0.5 * (cur + prev)
        prev = cur
        buf[idx] = nxt
        idx = (idx + 1) % period
    # Subtle stereo width via small sample offset
    right = np.roll(out, min(24, max(2, period // 8)))
    right[: min(24, max(2, period // 8))] = 0.0
    return np.stack([out, right], axis=1) * (0.45 * vel_norm)


def render_builtin_synth(
    doc: midi_ops.MidiDocument,
    bpm: float,
    total_frames: int,
    synth_name: str = "pluck",
    params: dict[str, Any] | None = None,
    start_frame: int = 0,
    timeline_frames: int | None = None,
) -> np.ndarray:
    params = params or {}
    if timeline_frames is None:
        timeline_frames = start_frame + total_frames
    start_frame = int(start_frame)
    timeline_frames = int(timeline_frames)
    out = np.zeros((total_frames, 2), dtype=np.float32)
    sec_per_beat = 60.0 / float(bpm)
    seed = int(params.get("seed", 1337))
    rng = np.random.default_rng(seed)

    # Track channel pitch-wheel (in semitones, +-2) and CC11 expression (0..1)
    wheel_events: dict[int, list[tuple[float, float]]] = {}
    expr_events: dict[int, list[tuple[float, float]]] = {}
    for c in doc.controls:
        t_s = c.beat * sec_per_beat
        if c.kind == "pitchwheel" and c.pitch is not None:
            wheel_events.setdefault(c.channel, []).append((t_s, (c.pitch / 8192.0) * 2.0))
        elif c.kind == "control_change" and c.control in (7, 11) and c.value is not None:
            expr_events.setdefault(c.channel, []).append((t_s, max(0.05, c.value / 127.0)))

    for n in doc.notes:
        s_t = n.start_beat * sec_per_beat
        d_t = max(0.02, n.dur_beat * sec_per_beat)
        i0 = max(0, int(round(s_t * S)))
        if i0 >= timeline_frames:
            continue

        if synth_name == "kit" or n.channel == 9:
            hit = _synth_drum_hit(n.pitch, n.velocity, seed)
            hit_end = min(timeline_frames, i0 + len(hit))
            lo = max(start_frame, i0)
            hi = min(start_frame + total_frames, hit_end)
            if hi > lo:
                out[lo - start_frame : hi - start_frame] += hit[lo - i0 : hi - i0]
            continue

        rel_s = float(params.get("release_s", 0.35 if synth_name == "pad" else 0.14))
        att_s = float(params.get("attack_s", 0.18 if synth_name == "pad" else 0.005))
        note_len = min(timeline_frames - i0, max(1, int(round((d_t + rel_s) * S))))
        if i0 + note_len <= start_frame:
            if synth_name == "pluck":
                period = max(2, int(round(S / max(20.0, _midi_hz(n.pitch)))))
                rng.uniform(-1.0, 1.0, period)
            continue
        u = np.arange(note_len, dtype=np.float32) / S
        vel_norm = (n.velocity / 127.0) ** 1.35

        # Pitch curve including pitch wheel
        w_list = wheel_events.get(n.channel)
        if w_list and w_list[0][0] <= s_t + u[-1]:
            wt = np.array([x[0] for x in w_list], dtype=np.float32)
            wv = np.array([x[1] for x in w_list], dtype=np.float32)
            semi_shift = np.interp(s_t + u, wt, wv, left=0.0)
            freq_arr = 440.0 * (2.0 ** ((n.pitch + semi_shift - 69.0) / 12.0))
            phase = np.cumsum((2.0 * np.pi * freq_arr) / S, dtype=np.float64).astype(np.float32)
        else:
            freq = _midi_hz(n.pitch)
            phase = (2.0 * np.pi * freq * u).astype(np.float32)

        if synth_name == "pluck":
            stereo = _karplus_strong(_midi_hz(n.pitch), note_len, vel_norm, rng)
        elif synth_name == "sub_bass":
            f = _midi_hz(n.pitch)
            p = phase + 0.04 * (1.0 - np.exp(-45.0 * u))
            mono = (np.sin(p) + 0.28 * np.sin(2.0 * p) + 0.12 * np.sin(3.0 * p)) * 0.42 * vel_norm
            stereo = np.stack([mono, mono], axis=1)
        elif synth_name == "pad":
            p1 = phase * 0.997
            p2 = phase * 1.003 + 0.4
            left = (np.sin(p1) + 0.35 * np.sin(2.0 * p1) + 0.15 * np.sin(3.0 * p1)) * 0.24 * vel_norm
            right = (np.sin(p2) + 0.35 * np.sin(2.0 * p2) + 0.15 * np.sin(3.0 * p2)) * 0.24 * vel_norm
            stereo = np.stack([left, right], axis=1)
        elif synth_name == "saw":
            # Soft additive saw (up to 10 harmonics below Nyquist)
            f = _midi_hz(n.pitch)
            max_h = max(1, min(10, int(16000.0 / max(20.0, f))))
            mono = sum(np.sin(phase * h) / h for h in range(1, max_h + 1)) * (0.28 * vel_norm)
            stereo = np.stack([mono, mono], axis=1)
        elif synth_name == "square":
            f = _midi_hz(n.pitch)
            max_h = max(1, min(9, int(16000.0 / max(20.0, f))))
            mono = sum(np.sin(phase * h) / h for h in range(1, max_h + 1, 2)) * (0.34 * vel_norm)
            stereo = np.stack([mono, mono], axis=1)
        elif synth_name == "triangle":
            mono = (2.0 / np.pi) * np.arcsin(np.sin(phase)) * (0.38 * vel_norm)
            stereo = np.stack([mono, mono], axis=1)
        else:  # sine
            mono = np.sin(phase) * (0.38 * vel_norm)
            stereo = np.stack([mono, mono], axis=1)

        # Envelope (attack + hold + release)
        env = np.ones(note_len, dtype=np.float32)
        n_att = min(note_len, max(1, int(round(att_s * S))))
        if n_att > 1:
            env[:n_att] = np.linspace(0.0, 1.0, n_att, dtype=np.float32)
        hold_idx = min(note_len, max(n_att, int(round(d_t * S))))
        if note_len > hold_idx:
            n_rel = note_len - hold_idx
            env[hold_idx:] = np.linspace(float(env[hold_idx - 1]), 0.0, n_rel, dtype=np.float32) ** 1.5

        e_list = expr_events.get(n.channel)
        if e_list:
            et = np.array([x[0] for x in e_list], dtype=np.float32)
            ev = np.array([x[1] for x in e_list], dtype=np.float32)
            env *= np.interp(s_t + u, et, ev).astype(np.float32)

        seg_lo = max(0, start_frame - i0)
        seg_hi = min(note_len, start_frame + total_frames - i0)
        if seg_hi > seg_lo:
            placed = stereo * env[:, None]
            dst = i0 - start_frame + seg_lo
            out[dst : dst + (seg_hi - seg_lo)] += placed[seg_lo:seg_hi]

    return out


def _midi_doc_to_seconds_messages(doc: midi_ops.MidiDocument, bpm: float) -> list[mido.Message]:
    sec_per_beat = 60.0 / float(bpm)
    msgs: list[mido.Message] = []
    for c in doc.controls:
        t = c.beat * sec_per_beat
        if c.kind == "control_change":
            msgs.append(
                mido.Message("control_change", channel=c.channel, control=int(c.control or 0), value=int(c.value or 0), time=t)
            )
        elif c.kind == "pitchwheel":
            msgs.append(mido.Message("pitchwheel", channel=c.channel, pitch=int(c.pitch or 0), time=t))
    for n in doc.notes:
        t0 = n.start_beat * sec_per_beat
        t1 = (n.start_beat + n.dur_beat) * sec_per_beat
        msgs.append(mido.Message("note_on", channel=n.channel, note=n.pitch, velocity=n.velocity, time=t0))
        msgs.append(mido.Message("note_off", channel=n.channel, note=n.pitch, velocity=0, time=t1))
    msgs.sort(key=lambda m: m.time)
    return msgs


def _load_audio_stereo_48k(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), always_2d=True, dtype="float32")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    if sr != S:
        g = math.gcd(S, sr)
        x = signal.resample_poly(x, S // g, sr // g, axis=0).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def _place_clips(
    src_audio: np.ndarray,
    clips: list[dict[str, Any]] | None,
    bar_s: float,
    total_frames: int,
    start_frame: int = 0,
) -> np.ndarray:
    out = np.zeros((total_frames, 2), dtype=np.float32)
    if not clips:
        src_off = max(0, int(start_frame))
        n = min(total_frames, max(0, len(src_audio) - src_off))
        if n > 0:
            out[:n] = src_audio[src_off : src_off + n]
        return out
    for clip in clips:
        start_bar = float(clip.get("start_bar", 0.0))
        trim_s = float(clip.get("trim_start_s", 0.0))
        trim_e = clip.get("trim_end_s")
        s_idx = max(0, int(round(trim_s * S)))
        e_idx = len(src_audio) if trim_e is None else min(len(src_audio), int(round(float(trim_e) * S)))
        if e_idx <= s_idx:
            continue
        seg = src_audio[s_idx:e_idx].copy()
        seg = _apply_fade(seg, float(clip.get("fade_in_s", 0.0)), float(clip.get("fade_out_s", 0.0)))
        seg *= db_to_lin(float(clip.get("gain_db", 0.0)))
        dst = int(round(start_bar * bar_s * S)) - int(start_frame)
        src_off = max(0, -dst)
        dst_off = max(0, dst)
        count = min(len(seg) - src_off, total_frames - dst_off)
        if count > 0:
            out[dst_off : dst_off + count] += seg[src_off : src_off + count]
    return out


class _BypassedStage:
    """Keeps a bypassed effect in place without processing audio.

    The wrapped Pedalboard stage stays constructible and inspectable so chain
    positions and automation.fx[].stage indices remain stable, while calling
    the stage is a no-op.
    """

    bypass = True

    def __init__(self, inner: Any):
        self._inner = inner

    def __call__(self, audio: np.ndarray, sample_rate: int, reset: bool = True) -> np.ndarray:
        return audio

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_inner":
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)


def _resolve_fx_stages(spec: str | list[dict[str, Any]], *, in_host: bool = False) -> list[Any]:
    import perform

    if isinstance(spec, str):
        spec = BUILTIN_CHAINS[spec] if spec in BUILTIN_CHAINS else perform.preset("chains", spec)["stages"]
    stages_raw = spec
    if not in_host and perform.needs_host({"stages": stages_raw}):
        raise ValueError("A path plug-in must go through _apply_fx in its own process")

    built: list[Any] = []
    for st in stages_raw:
        if "bypass" in st and not isinstance(st["bypass"], bool):
            raise ValueError("Effect stage bypass must be true or false")
        bypassed = bool(st.get("bypass"))
        if "vst" in st or "vst_path" in st:
            import perform

            stage_spec = {k: v for k, v in st.items() if k != "bypass"}
            vst_stages = perform.stages({"stages": [stage_spec]})
            if bypassed:
                built.extend(_BypassedStage(inner) for inner in vst_stages)
            else:
                built.extend(vst_stages)
        else:
            cls = getattr(pedalboard, st["fx"])
            instance = cls(**{k: v for k, v in st.items() if k not in ("fx", "bypass")})
            built.append(_BypassedStage(instance) if bypassed else instance)
    return built


def _apply_fx_stages(audio: np.ndarray, stages: list[Any]) -> np.ndarray:
    if not stages:
        return audio
    y = np.ascontiguousarray(audio.T, dtype=np.float32)
    for st in stages:
        y = _process_stage(st, y, reset=True)
    return np.ascontiguousarray(y.T, dtype=np.float32)


def _process_stage(stage, block, *, reset, automated=False):
    # Pedalboard infers the channel axis from the smaller dimension.
    frames = block.shape[1]
    padded = np.pad(block, ((0, 0), (0, 3 - frames))) if frames < 3 else block
    result = stage(padded, S, reset=reset)
    if result.shape != padded.shape:
        mode = "block automation" if automated else "fixed-length processing"
        raise ValueError(f"{type(stage).__name__} buffers audio and cannot support {mode}")
    return result[:, :frames]


def _automation_value(points: list[list[float]], bar_s: float, frame: float) -> float:
    pts = sorted(((float(b), float(v)) for b, v in points), key=lambda x: x[0])
    xs = np.array([b * bar_s * S for b, _ in pts], dtype=np.float64)
    ys = np.array([v for _, v in pts], dtype=np.float64)
    return float(np.interp(float(frame), xs, ys))


def _apply_fx_stages_automated(
    audio: np.ndarray,
    stages: list[Any],
    fx_auto: list[dict[str, Any]] | None,
    bar_s: float,
    start_frame: int = 0,
) -> np.ndarray:
    """Apply stages, segmenting only stages whose parameters are automated.

    Segmented blocks carry plugin state (reset only on the first block), so a
    reverb or delay keeps its tail across block boundaries. Stages without
    automation stay on the original whole-buffer path.
    """
    if not fx_auto:
        return _apply_fx_stages(audio, stages)
    if not stages:
        return audio
    entries_by_stage: dict[int, list[tuple[str, list[list[float]]]]] = {}
    for entry in fx_auto:
        if not isinstance(entry, dict):
            raise ValueError(f"Each fx automation entry must be an object, got {entry!r}")
        try:
            stage_idx = int(entry["stage"])
            param = entry["param"]
            points = entry.get("points") or []
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid fx automation entry: {entry!r}") from exc
        if stage_idx < 0 or stage_idx >= len(stages):
            raise ValueError(f"fx automation stage {stage_idx} is out of range for {len(stages)} stages")
        if not isinstance(param, str) or not hasattr(stages[stage_idx], param):
            raise ValueError(f"Effect stage {stage_idx} has no parameter {param!r}")
        entries_by_stage.setdefault(stage_idx, []).append((param, points))
    y = np.ascontiguousarray(audio.T, dtype=np.float32)
    n_frames = y.shape[1]
    if n_frames == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    for stage_idx, st in enumerate(stages):
        if isinstance(st, _BypassedStage):
            continue
        entries = entries_by_stage.get(stage_idx)
        if not entries:
            y = _process_stage(st, y, reset=True)
            continue
        pieces: list[np.ndarray] = []
        for pos in range(0, n_frames, FX_BLOCK):
            block = np.ascontiguousarray(y[:, pos : pos + FX_BLOCK])
            mid_frame = start_frame + pos + block.shape[1] // 2
            for param, points in entries:
                if points:
                    value = _automation_value(points, bar_s, mid_frame)
                    if not math.isfinite(value):
                        raise ValueError(f"Non-finite fx automation value for stage {stage_idx} parameter {param!r}")
                    setattr(st, param, value)
            pieces.append(_process_stage(st, block, reset=(pos == 0), automated=True))
        y = np.ascontiguousarray(np.concatenate(pieces, axis=1), dtype=np.float32)
    return np.ascontiguousarray(y.T, dtype=np.float32)


def _apply_fx(audio, spec, fx_auto=None, bar_s=1.0, start_frame=0, *, isolated=False):
    """Route path-based chains through the effect host, including automation."""
    import perform

    if isinstance(spec, str):
        spec = BUILTIN_CHAINS[spec] if spec in BUILTIN_CHAINS else perform.preset("chains", spec)["stages"]
    if perform.needs_host({"stages": spec}) or (isolated and any("vst" in stage for stage in spec)):
        return perform.run_host({
            "stages": spec,
            "daw": {"fx_auto": fx_auto, "bar_s": bar_s, "start_frame": start_frame},
        }, audio)
    return _apply_fx_stages_automated(audio, _resolve_fx_stages(spec), fx_auto, bar_s, start_frame)


def _render_raw_track(
    song_dir: Path,
    track: dict[str, Any],
    bpm: float,
    bar_s: float,
    render_frames: int,
    start_frame: int = 0,
    timeline_frames: int | None = None,
    vst_host_mode: str = vst_host.DEFAULT_MODE,
    vst_host_timeout: float = vst_host.DEFAULT_TIMEOUT,
    loop_end: int | None = None,
) -> np.ndarray:
    if timeline_frames is None:
        timeline_frames = start_frame + render_frames
    timeline_frames = int(timeline_frames)
    start_frame = int(start_frame)
    src_path = project.resolve_song_asset(song_dir, track["source"])
    kind = track["kind"]
    engine = track.get("engine") or {}
    etype = engine.get("type", "audio" if kind == "stem" else "synth")
    duration_s = timeline_frames / S
    clips = track.get("clips")
    full_window = start_frame == 0 and render_frames == timeline_frames

    def _from_full(raw: np.ndarray) -> np.ndarray:
        if raw.shape[0] != timeline_frames or clips:
            placed = _place_clips(raw, clips, bar_s, timeline_frames)
        else:
            placed = np.ascontiguousarray(raw[:timeline_frames], dtype=np.float32)
        if full_window:
            return placed
        out = np.zeros((render_frames, 2), dtype=np.float32)
        lo = start_frame
        hi = min(start_frame + render_frames, len(placed))
        if hi > lo:
            out[: hi - lo] = placed[lo:hi]
        return out

    def read_notes():
        doc = midi_ops.read_midi(src_path)
        if loop_end is not None:
            cutoff = loop_end * bpm / (60 * S)
            doc.notes = [n for n in doc.notes if n.start_beat < cutoff - 1e-9]
            doc.controls = [c for c in doc.controls if c.beat < cutoff]
        return doc

    if kind == "stem" or etype == "audio":
        src_audio = _load_audio_stereo_48k(src_path)
        buf = _place_clips(src_audio, clips, bar_s, render_frames, start_frame)
        if loop_end is not None:
            buf[max(0, loop_end - start_frame):] = 0
    elif clips and loop_end is not None and etype != "guitar":
        # A note's absolute onset depends on each clip's placement and trim.
        buf = np.zeros((render_frames, 2), dtype=np.float32)
        for clip in clips:
            offset = round(float(clip.get("start_bar", 0)) * bar_s * S)
            if offset >= loop_end:
                continue
            cutoff = loop_end - offset + round(float(clip.get("trim_start_s", 0)) * S)
            raw = _render_raw_track(
                song_dir, dict(track, clips=[], fx=[]), bpm, bar_s, timeline_frames,
                vst_host_mode=vst_host_mode, vst_host_timeout=vst_host_timeout, loop_end=cutoff,
            )
            buf += _place_clips(raw, [clip], bar_s, render_frames, start_frame)
    elif etype == "synth":
        doc = read_notes()
        if clips:
            raw = render_builtin_synth(
                doc, bpm, timeline_frames, synth_name=engine.get("name", "pluck"), params=engine.get("params"),
                timeline_frames=timeline_frames,
            )
            buf = _from_full(raw)
        else:
            buf = render_builtin_synth(
                doc, bpm, render_frames, synth_name=engine.get("name", "pluck"), params=engine.get("params"),
                start_frame=start_frame, timeline_frames=timeline_frames,
            )
    elif etype == "paw":
        import perform

        doc = read_notes()
        msgs = _midi_doc_to_seconds_messages(doc, bpm)
        params = dict(perform.preset("instruments", engine["preset"])["params"]) if engine.get("preset") else {}
        params.update(engine.get("params") or {})
        if vst_host_mode == "process":
            spec = {"path": str(perform.where(engine["name"])), "params": params}
            raw = vst_host.run_vst3_track(spec, msgs, duration_s, timeout=vst_host_timeout)
        else:
            raw = perform.play(engine["name"], msgs, duration_s, params)
        buf = _from_full(raw)
    elif etype == "sfz":
        import rack

        bank = Path(engine["path"])
        doc = read_notes()
        if not doc.notes:
            return np.zeros((render_frames, 2), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            scaled_mid = tmp_p / "scaled.mid"
            midi_ops.write_midi(
                midi_ops.MidiDocument(doc.ticks_per_beat, bpm, doc.time_signature, doc.notes, doc.controls),
                scaled_mid,
            )
            # rack.instrument uses the last MIDI event as its render horizon.
            # Leave room for release envelopes even after a trailing EOT gap.
            scaled = mido.MidiFile(scaled_mid)
            ticks = math.ceil(mido.second2tick(duration_s, scaled.ticks_per_beat, mido.bpm2tempo(bpm)))
            first = scaled.tracks[0]
            first[-1].time += max(0, ticks - sum(msg.time for msg in first))
            scaled.save(scaled_mid)
            raw = rack.instrument(bank, scaled_mid, tmp_p / "out.wav")
        buf = _from_full(raw)
    elif etype == "vst3":
        doc = read_notes()
        msgs = _midi_doc_to_seconds_messages(doc, bpm)
        if vst_host_mode == "process":
            # The plug-in runs in a child process; see vst_host.py.
            raw = vst_host.run_vst3_track(engine, msgs, duration_s, timeout=vst_host_timeout)
        else:
            plugin = pedalboard.load_plugin(str(engine["path"]))
            for k, v in (engine.get("params") or {}).items():
                setattr(plugin, k, v)
            out = plugin(msgs, duration=duration_s, sample_rate=S, num_channels=2, buffer_size=BLOCK, reset=True)
            raw = np.ascontiguousarray(out.T, dtype=np.float32)
        buf = _from_full(raw)
    elif etype == "guitar":
        import guitar

        job = json.loads(src_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            parts = guitar.print_lead(folder=Path(tmp) / "g", **job)
            raw = np.ascontiguousarray(sum(parts.values()), dtype=np.float32)
        buf = _from_full(raw)
        if loop_end is not None:
            buf[max(0, loop_end - start_frame):] = 0
    else:
        raise ValueError(f"Unsupported track engine type: {etype}")

    fx_specs = track.get("fx") or []
    if fx_specs:
        auto = track.get("automation") or {}
        fx_auto = auto.get("fx") if isinstance(auto, dict) else None
        buf = _apply_fx(buf, fx_specs, fx_auto, bar_s, start_frame, isolated=vst_host_mode == "process")
    if not np.isfinite(buf).all():
        raise FloatingPointError(f"Non-finite audio in track '{track['id']}'")
    return buf


def _raw_dependencies(track):
    """Include external assets which can change without a song.json edit."""
    import perform

    engine = track.get("engine") or {}
    kind = engine.get("type")
    deps = {}
    if kind == "sfz":
        bank = Path(engine["path"])
        deps["bank"] = project.file_sha256(bank)
        text = bank.read_text(encoding="utf-8-sig", errors="replace")
        # Only reuse simple banks. Includes, macros and default_path require
        # the sampler's parser to resolve the actual set of samples.
        if re.search(r"#|\$|default_path\s*=|\ufffd", text, re.I):
            deps["dynamic_sfz"] = True
        samples = re.findall(r"\bsample\s*=\s*(.+?)(?=\s+\w+\s*=|\s*<|//|$)", text, re.M | re.I)
        for sample in sorted(set(samples)):
            path = bank.parent / sample.strip().strip('"')
            if path.is_file():
                deps[sample] = project.file_sha256(path)
            elif not sample.startswith("*"):
                deps["dynamic_sfz"] = True
    elif kind == "paw":
        deps["instrument"] = project.file_sha256(perform.where(engine["name"]))
        if engine.get("preset"):
            deps["preset"] = perform.preset("instruments", engine["preset"])
    elif kind == "vst3" and engine.get("path"):
        binary = Path(engine["path"])
        if binary.is_file():
            deps["instrument"] = project.file_sha256(binary)
    fx = track.get("fx") or []
    if isinstance(fx, str):
        fx = BUILTIN_CHAINS[fx] if fx in BUILTIN_CHAINS else perform.preset("chains", fx)["stages"]
        deps["chain"] = fx
    for stage in fx:
        if "vst_path" in stage:
            path = perform.plugin_path(stage)
            deps[str(path)] = project.file_sha256(path)
    return deps


def _track_cache_key(
    song_dir: Path,
    track: dict[str, Any],
    bpm: float,
    render_frames: int,
    start_frame: int = 0,
    timeline_frames: int | None = None,
    vst_host_mode: str | None = None,
    bar_s: float | None = None,
    loop_end: int | None = None,
    dependencies: dict | None = None,
) -> str:
    if timeline_frames is None:
        timeline_frames = start_frame + render_frames
    src_path = project.resolve_song_asset(song_dir, track["source"])
    payload = {
        "source_sha256": project.file_sha256(src_path),
        "kind": track["kind"],
        "engine": track.get("engine"),
        "clips": track.get("clips"),
        "fx": track.get("fx") or [],
        "bpm": float(bpm),
        "render_frames": int(render_frames),
    }
    if dependencies:
        payload["dependencies"] = dependencies
    if bar_s is not None and (track.get("clips") or (track.get("automation") or {}).get("fx")):
        payload["bar_s"] = bar_s
    if loop_end is not None:
        payload["loop_end"] = loop_end
    if track["kind"] == "midi" and (track.get("engine") or {}).get("type", "synth") == "synth":
        payload["synth_version"] = 2
    if start_frame or timeline_frames != render_frames:
        payload["start_frame"] = int(start_frame)
        payload["timeline_frames"] = int(timeline_frames)
    auto = track.get("automation")
    if isinstance(auto, dict) and auto.get("fx"):
        payload["fx_automation"] = auto["fx"]
    if vst_host_mode and vst_host_mode != vst_host.DEFAULT_MODE:
        payload["vst_host"] = vst_host_mode
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _automation_curve(
    points: list[list[float]] | None,
    default_val: float,
    bar_s: float,
    total_frames: int,
    start_frame: int = 0,
) -> np.ndarray:
    if not points:
        return np.full(total_frames, float(default_val), dtype=np.float32)
    pts = sorted(((float(b), float(v)) for b, v in points), key=lambda x: x[0])
    xs = np.array([b * bar_s * S for b, _ in pts], dtype=np.float64)
    ys = np.array([v for _, v in pts], dtype=np.float64)
    grid = np.arange(start_frame, start_frame + total_frames, dtype=np.float64)
    return np.interp(grid, xs, ys).astype(np.float32)


def _apply_pan_and_gain(
    buf: np.ndarray,
    gain_db: float,
    pan: float,
    automation: dict[str, list[list[float]]] | None,
    bar_s: float,
    start_frame: int = 0,
) -> np.ndarray:
    n_frames = len(buf)
    auto = automation or {}
    g_curve = _automation_curve(auto.get("gain_db"), gain_db, bar_s, n_frames, start_frame)
    p_curve = np.clip(_automation_curve(auto.get("pan"), pan, bar_s, n_frames, start_frame), -1.0, 1.0)
    lin_gain = np.power(10.0, g_curve / 20.0).astype(np.float32)
    theta = (p_curve + 1.0) * (math.pi * 0.25)
    left_g = np.cos(theta).astype(np.float32) * math.sqrt(2.0) * lin_gain
    right_g = np.sin(theta).astype(np.float32) * math.sqrt(2.0) * lin_gain
    out = np.empty_like(buf)
    out[:, 0] = buf[:, 0] * left_g
    out[:, 1] = buf[:, 1] * right_g
    return out


def master_chain_stages(song: dict[str, Any]) -> list[Any]:
    """Resolve a song's master.fx list to Pedalboard stages (empty when unset)."""
    master = song.get("master") or {}
    spec = master.get("fx") or []
    if not spec:
        return []
    if not isinstance(spec, (list, str)):
        raise ValueError("master.fx must be a list of effect stages")
    return _resolve_fx_stages(spec)


def apply_reference_match(
    mix: np.ndarray,
    reference: np.ndarray | str | Path,
    match: list[str] | None = None,
    amount: float = 0.0,
) -> np.ndarray:
    """Blend a mix towards a reference: corrective gain, smooth spectrum, stereo width."""
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(float(amount)):
        raise ValueError("amount must be a finite number between 0 and 1")
    amount = float(amount)
    if amount < 0.0 or amount > 1.0:
        raise ValueError("amount must be between 0 and 1")
    known = ("rms", "spectrum", "width", "peak")
    if match is None:
        names = list(known)
    else:
        if isinstance(match, str) or not isinstance(match, (list, tuple)):
            raise ValueError("match must be a list of match names")
        names = []
        for item in match:
            if item not in known:
                raise ValueError(f"Unknown reference match {item!r}; expected one of {known}")
            if item not in names:
                names.append(item)
    mix_arr = np.asarray(mix, dtype=np.float64)
    if mix_arr.ndim != 2 or mix_arr.shape[1] != 2:
        raise ValueError("mix must be a stereo (frames, 2) array")
    if isinstance(reference, (str, Path)):
        ref_path = Path(reference)
        if not ref_path.is_file():
            raise FileNotFoundError(f"Reference audio not found: {ref_path}")
        ref_arr = np.asarray(compare.decode(ref_path, 0.0, None), dtype=np.float64)
    else:
        ref_arr = np.asarray(reference, dtype=np.float64)
        if ref_arr.ndim != 2 or ref_arr.shape[1] != 2:
            raise ValueError("reference must be a stereo (frames, 2) array or an audio file path")
    out = mix_arr.copy()
    n = len(out)
    if n == 0:
        return np.ascontiguousarray(out, dtype=np.float32)
    if len(ref_arr) < n:
        ref_arr = np.concatenate([ref_arr, np.zeros((n - len(ref_arr), 2), dtype=np.float64)], axis=0)
    elif len(ref_arr) > n:
        ref_arr = ref_arr[:n]
    if amount == 0.0 or not names:
        return np.ascontiguousarray(out, dtype=np.float32)
    if "spectrum" in names:
        centres, mix_db = compare.thirds(out)
        _, ref_db = compare.thirds(ref_arr)
        corr = np.clip(ref_db - mix_db, -18.0, 18.0) * amount
        if len(corr) >= 3:
            corr = np.convolve(corr, np.array([0.25, 0.5, 0.25], dtype=np.float64), mode="same")
        freqs = np.fft.rfftfreq(n, 1.0 / S)
        logf = np.log2(np.clip(freqs, centres[0], centres[-1]))
        gain_db = np.interp(logf, np.log2(centres), corr)
        gain = np.power(10.0, gain_db / 20.0)
        for ch in range(2):
            spec = np.fft.rfft(out[:, ch])
            out[:, ch] = np.fft.irfft(spec * gain, n=n)
    if "width" in names:
        def width(x):
            l, r = x.T
            return float(compare.db(compare.rms((l - r) / 2)) - compare.db(compare.rms((l + r) / 2)))

        sm = width(out)
        sr = width(ref_arr)
        mid = (out[:, 0] + out[:, 1]) * 0.5
        side = (out[:, 0] - out[:, 1]) * 0.5
        side_rms = float(np.sqrt(np.mean(np.square(side)))) if len(side) else 0.0
        if side_rms > 1e-9 or sr <= sm:
            delta = float(np.clip((sr - sm) * amount, -30.0, 30.0))
            side = side * (10.0 ** (delta / 20.0))
            out[:, 0] = mid + side
            out[:, 1] = mid - side
    if "rms" in names or "peak" in names:
        eps = 1e-12
        to_db = lambda v: float(20.0 * np.log10(max(float(v), eps)))
        ref_rms = float(np.sqrt(np.mean(np.square(ref_arr))))
        mix_rms = float(np.sqrt(np.mean(np.square(out))))
        ref_peak = float(np.max(np.abs(ref_arr))) if ref_arr.size else 0.0
        if "rms" in names and ref_rms > eps and mix_rms > eps:
            db = (to_db(ref_rms) - to_db(mix_rms)) * amount
            out = out * (10.0 ** (db / 20.0))
        if "peak" in names and ref_peak > eps:
            cur_peak = float(np.max(np.abs(out))) if out.size else 0.0
            if cur_peak > eps:
                if "rms" in names:
                    if cur_peak > ref_peak:
                        db = (to_db(ref_peak) - to_db(cur_peak)) * amount
                        out = out * (10.0 ** (db / 20.0))
                else:
                    db = (to_db(ref_peak) - to_db(cur_peak)) * amount
                    out = out * (10.0 ** (db / 20.0))
    return np.ascontiguousarray(out, dtype=np.float32)


def _measure_loudness(audio: np.ndarray) -> dict[str, float]:
    measured = compare.loudness(audio)
    lufs = float(measured["lufs"])
    tp = float(measured["true_peak"])
    return {
        "lufs": lufs,
        "lra": float(measured["lra"]),
        "true_peak_dbtp": tp,
        "true_peak_dbfs": tp,
        "max_momentary": float(measured.get("max_momentary", lufs)),
        "max_short_term": float(measured.get("max_short_term", lufs)),
    }


def _apply_sidechain(
    stems: dict[str, np.ndarray],
    sc_cfg: dict[str, Any] | None,
) -> None:
    if not sc_cfg:
        return
    key_id = sc_cfg.get("key_track")
    if not key_id or key_id not in stems:
        return
    key = np.max(np.abs(stems[key_id]), axis=1).astype(np.float64)
    if float(np.max(key)) < 1e-8:
        return
    att_a = math.exp(-1.0 / max(1.0, float(sc_cfg.get("attack_ms", 5.0)) * 0.001 * S))
    rel_a = math.exp(-1.0 / max(1.0, float(sc_cfg.get("release_ms", 120.0)) * 0.001 * S))
    env = np.empty(len(key), dtype=np.float64)
    cur = 0.0
    for i, x in enumerate(key):
        a = att_a if x > cur else rel_a
        cur = a * cur + (1.0 - a) * x
        env[i] = cur
    norm_env = (env / max(1e-8, float(np.max(env)))).astype(np.float32)[:, None]
    for tid, amount in (sc_cfg.get("targets") or {}).items():
        if tid in stems:
            stems[tid] = stems[tid] * (1.0 - float(amount) * norm_env)


def _wrap_loop_buffer(buf: np.ndarray, start_f: int, end_f: int) -> np.ndarray:
    body = buf[start_f:end_f].copy()
    tail = buf[end_f:]
    if len(tail) > 0 and len(body) > 0:
        w = min(len(body), len(tail))
        body[:w] += tail[:w]
    return body


def _ebur128(wav_path: Path) -> dict[str, float]:
    measured = _measure_loudness(_load_audio_stereo_48k(wav_path))
    return {key: measured[key] for key in ("lufs", "lra", "true_peak_dbfs")}


def _encode_flac_24(wav_path: Path, flac_path: Path) -> None:
    cp = sp.run(
        [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
            "-bits_per_raw_sample",
            "24",
            str(flac_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if cp.returncode != 0:
        raise RuntimeError(f"ffmpeg flac encode failed: {cp.stderr}")


def _freeze_wav_peak_timestamp(path: Path) -> None:
    """Zero the wall-clock timestamp libsndfile writes in the PEAK chunk of a float WAV.

    Without this two renders of the same audio differ by those four bytes, so a
    render is not byte-reproducible. Peak values and every other byte are kept.
    """
    data = bytearray(path.read_bytes())
    pos = 12
    while pos + 8 <= len(data):
        chunk = bytes(data[pos : pos + 4])
        size = int.from_bytes(data[pos + 4 : pos + 8], "little")
        if chunk == b"PEAK" and size >= 8 and pos + 16 <= len(data):
            if bytes(data[pos + 12 : pos + 16]) != b"\x00\x00\x00\x00":
                data[pos + 12 : pos + 16] = b"\x00\x00\x00\x00"
                path.write_bytes(bytes(data))
            return
        if chunk == b"data":
            return
        pos += 8 + size + (size & 1)


def _write_wav_atomic(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp.wav")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        sf.write(str(tmp), audio, S, subtype="FLOAT")
        _freeze_wav_peak_timestamp(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _render_name(name: str) -> str:
    if (not name or name.endswith((".", " ")) or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            or re.match(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)", name, re.I)):
        raise ValueError(f"Invalid render name: {name!r}")
    return name


def _song_fingerprint(root, song, active):
    assets = {
        tid: project.file_sha256(project.resolve_song_asset(root, song["tracks"][tid]["source"]))
        for tid in active
    }
    return hashlib.sha256(json.dumps([song, assets], sort_keys=True).encode()).hexdigest()


def _export_files(root: Path, tag: str) -> dict[str, Path]:
    # Reusing a tag can leave old files on disk. Only the receipt identifies
    # the stems and returns that actually played in the last completed mix.
    folder = root / "renders" / _render_name(tag)
    receipt = folder / "render_receipt.json"
    if (folder / ".publishing").exists():
        raise ValueError("Render is being published. Retry the export when it finishes.")
    if not receipt.is_file():
        render_song(root, tag=tag, encode_flac=False, measure_loudness=False, final=True)
    mix = json.loads(receipt.read_text(encoding="utf-8"))
    if mix.get("partial") or mix.get("track_errors"):
        raise ValueError("Cannot export a partial render. Fix the failed tracks and render again.")
    project.verify_locks(root)
    song = project.load_song(root)
    if (not set(mix["track_stats"]).issubset(song["tracks"])
            or mix.get("song_sha256") != _song_fingerprint(root, song, mix["track_stats"])):
        raise ValueError("Render is stale. Render the current song again before exporting.")
    files = {}
    for key, subdir, prefix in (("track_stats", "stems", ""), ("return_stats", "returns", "return_")):
        for name in mix[key]:
            path = folder / subdir / f"{_render_name(name)}.wav"
            if not path.is_file():
                raise FileNotFoundError(path)
            if (prefix + name).casefold() in {key.casefold() for key in files}:
                raise ValueError(f"Duplicate export name: {prefix + name}")
            files[prefix + name] = path
    if not files:
        raise ValueError("No rendered stems available to export")
    return files


def _publish_render(folder, stems, returns, master, receipt):
    """Finish every fallible encoder first. Install the receipt last, rolling
    back file replacements on failure. Preserve unrelated files such as AI masters.
    """
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".render-") as work:
        stage = Path(work) / "new"
        backup = Path(work) / "old"
        for subdir, group in (("stems", stems), ("returns", returns)):
            for name, audio in group.items():
                _write_wav_atomic(stage / subdir / f"{name}.wav", audio)
        _write_wav_atomic(stage / "master.wav", master)
        if receipt["master_flac"]:
            _encode_flac_24(stage / "master.wav", stage / "master.flac")
        manifest = Path("render_receipt.json")
        (stage / manifest).write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
        files = [p.relative_to(stage) for p in stage.rglob("*.wav")]
        files.extend([Path("master.flac"), manifest])
        folder.mkdir(exist_ok=True)
        installed = []
        lock = folder / ".publishing"
        lock.mkdir()
        try:
            for rel in files:
                target = folder / rel
                target.parent.mkdir(exist_ok=True)
                if target.is_file():
                    (backup / rel).parent.mkdir(exist_ok=True, parents=True)
                    # Keep the live file readable until its atomic replacement.
                    try:
                        os.link(target, backup / rel)
                    except OSError:
                        shutil.copy2(target, backup / rel)
                if (stage / rel).is_file():
                    os.replace(stage / rel, target)
                elif rel == Path("master.flac") and target.is_file():
                    target.unlink()
                else:
                    continue
                installed.append(rel)
        except BaseException:
            for rel in reversed(installed):
                if (backup / rel).is_file():
                    os.replace(backup / rel, folder / rel)
                else:
                    (folder / rel).unlink(missing_ok=True)
            raise
        finally:
            lock.rmdir()


def render_song(
    song_dir: Path,
    tag: str = "latest",
    use_cache: bool = True,
    encode_flac: bool = True,
    measure_loudness: bool = True,
    start_bar: float | None = None,
    end_bar: float | None = None,
    preroll_s: float = 0.0,
    master_override: dict[str, Any] | None = None,
    vst_host_mode: str | None = None,
    vst_host_timeout: float | None = None,
    *,
    final: bool = False,
) -> dict[str, Any]:
    root = Path(song_dir).resolve()
    host_mode, host_source = vst_host.resolve_mode(vst_host_mode)
    host_timeout = vst_host.resolve_timeout(vst_host_timeout) if host_mode == "process" else vst_host.DEFAULT_TIMEOUT
    song = project.load_song(root)
    if master_override is not None:
        # Candidate renders evaluate a master proposal without touching song.json.
        if not isinstance(master_override, dict):
            raise ValueError("master_override must be an object")
        song = dict(song)
        song["master"] = master_override
    project.verify_locks(root)
    _render_name(tag)
    for group in (song.get("tracks", {}), song.get("returns") or {}):
        if len({_render_name(name).casefold() for name in group}) != len(group):
            raise ValueError("Render names must be distinct ignoring case")

    def _range_number(value: Any, what: str) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{what} must be a finite number")
        return float(value)

    start_bar_v = _range_number(start_bar, "start_bar")
    end_bar_v = _range_number(end_bar, "end_bar")
    preroll_v = _range_number(preroll_s, "preroll_s")
    if preroll_v is None:
        preroll_v = 0.0
    if preroll_v < 0.0:
        raise ValueError("preroll_s must be >= 0")
    bars = int(song["bars"])
    if start_bar_v is not None and start_bar_v < 0.0:
        raise ValueError("start_bar must be >= 0")
    if start_bar_v is not None and start_bar_v >= bars:
        raise ValueError(f"start_bar {start_bar_v} is outside the song ({bars} bars)")
    if end_bar_v is not None:
        if end_bar_v <= 0.0:
            raise ValueError("end_bar must be > 0")
        if end_bar_v > bars:
            raise ValueError(f"end_bar {end_bar_v} exceeds the song length ({bars} bars)")
    if start_bar_v is not None and end_bar_v is not None and end_bar_v <= start_bar_v:
        raise ValueError("end_bar (exclusive) must be greater than start_bar")
    range_requested = start_bar_v is not None or end_bar_v is not None or preroll_v > 0.0

    bpm = float(song["bpm"])
    ts = tuple(song.get("time_signature", [4, 4]))
    bpb = midi_ops.beats_per_bar((int(ts[0]), int(ts[1])))
    bar_s = bpb * (60.0 / bpm)
    loop_cfg = song.get("loop") or {}
    loop_enabled = bool(loop_cfg.get("enabled", False))

    loop_trim: tuple[int, int] | None = None
    if loop_enabled:
        l_start_bar = float(loop_cfg.get("start_bar", 0))
        l_end_bar = float(loop_cfg["end_bar"] if loop_cfg.get("end_bar") is not None else bars)
        tail_wrap_s = float(loop_cfg.get("tail_wrap_s", 2.0))
        if not (0 <= l_start_bar < l_end_bar <= bars) or tail_wrap_s < 0:
            raise ValueError("Invalid loop range or tail")
        render_s = l_end_bar * bar_s + tail_wrap_s
        l_start_f = int(round(l_start_bar * bar_s * S))
        l_end_f = int(round(l_end_bar * bar_s * S))
        timeline_frames = max(1, int(round(render_s * S)))
        window_frames = timeline_frames
        render_start_frame = 0
        preroll_frames = 0
        if l_end_f <= l_start_f:
            raise ValueError("Loop is shorter than one frame")
        if range_requested:
            rs = int(round((start_bar_v or 0.0) * bar_s * S))
            re = int(round(end_bar_v * bar_s * S)) if end_bar_v is not None else l_end_f
            rs = max(l_start_f, rs)
            re = min(re, l_end_f)
            if re <= rs:
                raise ValueError("start_bar is at or past end_bar")
            loop_trim = (rs - l_start_f, re - l_start_f)
            range_start_f, range_end_f = rs, re
            preroll_frames = min(int(round(preroll_v * S)), rs)
        else:
            range_start_f, range_end_f = l_start_f, l_end_f
    else:
        tail_pad_s = float((song.get("master") or {}).get("tail_pad_s", 2.0))
        render_s = bars * bar_s + tail_pad_s
        timeline_frames = max(1, int(round(render_s * S)))
        range_start_f = int(round((start_bar_v or 0.0) * bar_s * S))
        if end_bar_v is not None:
            range_end_f = int(round(end_bar_v * bar_s * S))
        else:
            range_end_f = timeline_frames
        range_end_f = min(range_end_f, timeline_frames)
        if (range_requested or start_bar_v is not None) and range_start_f >= range_end_f:
            raise ValueError("start_bar is at or past end_bar")
        if range_requested:
            preroll_frames = min(int(round(preroll_v * S)), range_start_f)
            render_start_frame = range_start_f - preroll_frames
            window_frames = range_end_f - render_start_frame
        else:
            range_start_f = 0
            range_end_f = timeline_frames
            preroll_frames = 0
            render_start_frame = 0
            window_frames = timeline_frames

    trim_range: tuple[int, int] | None
    if loop_enabled:
        out_frames = max(0, l_end_f - l_start_f)
        trim_range = loop_trim
    else:
        out_frames = window_frames
        trim_range = (preroll_frames, window_frames) if range_requested else None

    tracks: dict[str, dict[str, Any]] = song.get("tracks", {})
    any_solo = any(bool(t.get("solo")) for t in tracks.values())

    cache_dir = root / ".paw_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    rendered_tracks: list[str] = []
    cached_tracks: list[str] = []
    track_errors: dict[str, str] = {}
    raw_files: dict[str, str] = {}
    stems: dict[str, np.ndarray] = {}
    return_inputs: dict[str, np.ndarray] = {}
    return_specs: dict[str, dict[str, Any]] = song.get("returns") or {}

    for tid, track in tracks.items():
        active = (not bool(track.get("mute"))) and (not any_solo or bool(track.get("solo")))
        if not active:
            continue
        loop_end = l_end_f if loop_enabled else None
        try:
            deps = _raw_dependencies(track)
            key = _track_cache_key(root, track, bpm, window_frames, render_start_frame, timeline_frames,
                                   vst_host_mode=host_mode, bar_s=bar_s, loop_end=loop_end, dependencies=deps)
            c_file = cache_dir / f"{tid}_{key[:16]}.wav"
            hit = False
            if use_cache and not deps.get("dynamic_sfz") and c_file.is_file():
                try:
                    raw, sr = sf.read(str(c_file), always_2d=True, dtype="float32")
                    hit = sr == S and raw.shape == (window_frames, 2) and np.isfinite(raw).all()
                except sf.LibsndfileError:
                    hit = False
            if hit:
                cached_tracks.append(tid)
            else:
                raw = _render_raw_track(
                    root, track, bpm, bar_s, window_frames, render_start_frame, timeline_frames,
                    vst_host_mode=host_mode, vst_host_timeout=host_timeout, loop_end=loop_end,
                )
                if raw.shape != (window_frames, 2):
                    raise ValueError(f"Unexpected frame count or channels for track '{tid}'")
                _write_wav_atomic(c_file, raw)
                rendered_tracks.append(tid)
            raw_files[tid] = c_file.name
        except (RuntimeError, ValueError, OSError, FloatingPointError) as exc:
            instrument = (track.get("engine") or {}).get("type") in ("vst3", "paw", "sfz")
            chain = track.get("fx") or []
            hosted_fx = isinstance(chain, str) or any("vst_path" in stage or "vst" in stage for stage in chain)
            if host_mode != "process" or not (instrument or hosted_fx):
                raise
            track_errors[tid] = str(exc)
            continue

        processed = _apply_pan_and_gain(
            raw,
            float(track.get("gain_db", 0.0)),
            float(track.get("pan", 0.0)),
            track.get("automation"),
            bar_s,
            render_start_frame,
        )
        stems[tid] = processed

        auto = track.get("automation")
        send_auto = (auto.get("sends") if isinstance(auto, dict) else None) or {}
        sends = dict(track.get("sends") or {})
        for name, points in send_auto.items():
            if points:
                sends.setdefault(name, 0.0)
        for bus_name, send_db in sends.items():
            if bus_name not in return_specs:
                raise KeyError(f"Track '{tid}' sends to unknown return bus '{bus_name}'")
            points = send_auto.get(bus_name) if isinstance(send_auto, dict) else None
            if points:
                send_curve = _automation_curve(points, float(send_db), bar_s, len(processed), render_start_frame)
                send_gain = np.power(10.0, send_curve.astype(np.float64) / 20.0).astype(np.float32)
                send_buf = processed * send_gain[:, None]
            else:
                send_buf = processed * db_to_lin(float(send_db))
            if bus_name in return_inputs:
                return_inputs[bus_name] += send_buf
            else:
                return_inputs[bus_name] = send_buf.copy()

    if final and track_errors:
        raise ValueError(f"Cannot publish partial final render. Failed tracks: {', '.join(track_errors)}")
    master_cfg = song.get("master") or {}
    sidechain_cfg = master_cfg.get("sidechain")
    if sidechain_cfg:
        _apply_sidechain(stems, sidechain_cfg)

    returns_out: dict[str, np.ndarray] = {}
    for bus_name, bus_spec in return_specs.items():
        if bus_name not in return_inputs:
            continue
        wet = _apply_fx(return_inputs[bus_name], bus_spec["chain"], isolated=host_mode == "process")
        wet *= db_to_lin(float(bus_spec.get("gain_db", 0.0)))
        returns_out[bus_name] = wet

    # Apply loop tail-wrap uniformly to all stems and returns so sums remain exact
    if loop_enabled:
        for tid in list(stems):
            stems[tid] = _wrap_loop_buffer(stems[tid], l_start_f, l_end_f)
        for bus_name in list(returns_out):
            returns_out[bus_name] = _wrap_loop_buffer(returns_out[bus_name], l_start_f, l_end_f)

    dry_and_wet = list(stems.values()) + list(returns_out.values())
    if dry_and_wet:
        master = np.sum(dry_and_wet, axis=0, dtype=np.float64).astype(np.float32)
    else:
        master = np.zeros((out_frames, 2), dtype=np.float32)

    master_fx_spec = master_cfg.get("fx") or []
    if master_fx_spec:
        master = _apply_fx(master, master_fx_spec, isolated=host_mode == "process")

    master_gain_db = float(master_cfg.get("gain_db", 0.0))
    if master_gain_db != 0.0:
        master = master * db_to_lin(master_gain_db)

    ceiling_db = master_cfg.get("ceiling_db")
    if ceiling_db is not None:
        lim = pedalboard.Limiter(threshold_db=float(ceiling_db), release_ms=80.0)
        master = np.ascontiguousarray(_process_stage(lim, master.T.copy(), reset=True).T, dtype=np.float32)

    def _trim(buf: np.ndarray) -> np.ndarray:
        if trim_range is None:
            return buf
        lo, hi = trim_range
        return np.ascontiguousarray(buf[lo:hi])

    if trim_range is not None:
        for tid in list(stems):
            stems[tid] = _trim(stems[tid])
        for bus_name in list(returns_out):
            returns_out[bus_name] = _trim(returns_out[bus_name])
        master = _trim(master)

    reference_info = None
    reference_applied = False
    reference_cfg = master_cfg.get("reference")
    if isinstance(reference_cfg, dict) and reference_cfg.get("path"):
        ref_path = Path(str(reference_cfg["path"]))
        if not ref_path.is_absolute():
            ref_path = project.resolve_song_asset(root, str(reference_cfg["path"]))
        if not ref_path.is_file():
            raise FileNotFoundError(f"Reference audio not found: {ref_path}")
        ref_audio = compare.decode(ref_path, range_start_f / S, len(master) / S)
        match_cfg = reference_cfg.get("match")
        amount_cfg = reference_cfg.get("amount", 0.0)
        master = apply_reference_match(master, np.asarray(ref_audio, dtype=np.float32), match_cfg, amount_cfg)
        reference_applied = True
        reference_info = {
            "path": str(reference_cfg["path"]),
            "resolved_path": str(ref_path),
            "match": list(match_cfg) if isinstance(match_cfg, (list, tuple)) else None,
            "amount": float(amount_cfg),
        }

    normalize_flag = bool(master_cfg.get("normalize", False))
    target_raw = master_cfg.get("loudness_target_lufs")
    target_lufs: float | None = None
    if target_raw is not None:
        if isinstance(target_raw, bool) or not isinstance(target_raw, (int, float)) or not math.isfinite(float(target_raw)):
            raise ValueError("master.loudness_target_lufs must be a finite number or null")
        target_lufs = float(target_raw)
    normalized = bool(normalize_flag and target_lufs is not None)
    normalize_gain_db: float | None = None
    if normalized:
        pre = compare.loudness(master)
        cur_lufs = float(pre["lufs"])
        # EBU R128's absolute gate and sub-400 ms readings are not a gain target.
        if len(master) < round(0.4 * S) or not math.isfinite(cur_lufs) or cur_lufs <= -70.0:
            normalize_gain_db = 0.0
        else:
            normalize_gain_db = float(target_lufs) - cur_lufs
            master = master * db_to_lin(normalize_gain_db)
    tp_cfg = master_cfg.get("true_peak_ceiling_dbtp", -1.0)
    if normalized and tp_cfg is not None:
        if isinstance(tp_cfg, bool) or not isinstance(tp_cfg, (int, float)) or not math.isfinite(float(tp_cfg)):
            raise ValueError("master.true_peak_ceiling_dbtp must be a finite number or null")
        tp_ceiling = float(tp_cfg)
        tp_after = float(compare.loudness(master)["true_peak"])
        if tp_after > tp_ceiling:
            lim = pedalboard.Limiter(threshold_db=tp_ceiling, release_ms=80.0)
            master = np.ascontiguousarray(
                _process_stage(lim, np.ascontiguousarray(master.T, dtype=np.float32), reset=True).T, dtype=np.float32
            )
            tp_check = float(compare.loudness(master)["true_peak"])
            if tp_check > tp_ceiling:
                master = master * db_to_lin(tp_ceiling - tp_check)

    # The limiter applies makeup gain, and matching/normalization follow it.
    # Apply one final linked attenuation, shared by WAV and integer FLAC.
    if not np.isfinite(master).all():
        raise FloatingPointError("Non-finite master audio")
    limit = db_to_lin(ceiling_db) if ceiling_db is not None else math.inf
    if encode_flac:
        limit = min(limit, 1.0 - 2 ** -23)
    peak = float(np.max(np.abs(master)))
    attenuation = 1.0
    if peak > limit:
        attenuation = float(np.nextafter(np.float32(limit / peak), np.float32(0)))
        master *= attenuation
    master_info = {
        "peak_gain_db": float(compare.db(attenuation)),
        "gain_db": master_gain_db,
        "fx": master_fx_spec if isinstance(master_fx_spec, list) else [master_fx_spec],
        "normalized": normalized,
        "target": target_lufs,
        "normalize": normalize_flag,
        "normalize_gain_db": normalize_gain_db,
        "true_peak_ceiling_dbtp": master_cfg.get("true_peak_ceiling_dbtp"),
    }

    out_dir = root / "renders" / tag
    master_wav = out_dir / "master.wav"
    master_flac = out_dir / "master.flac"

    # Null check when linear sum (no master chain, ceiling limiter, gain, normalise or reference)
    null_residual = None
    dry_and_wet = list(stems.values()) + list(returns_out.values())
    if (
        ceiling_db is None
        and attenuation == 1.0
        and master_gain_db == 0.0
        and not master_fx_spec
        and not normalized
        and not reference_applied
        and dry_and_wet
    ):
        ref_sum = np.sum(dry_and_wet, axis=0, dtype=np.float32)
        null_residual = float(np.max(np.abs(master - ref_sum)))

    end_256_peak = float(np.max(np.abs(master[-min(256, len(master)) :]))) if len(master) else 0.0

    seam_info = None
    if loop_enabled and len(master) > 2:
        seam_step = float(np.max(np.abs(master[0] - master[-1])))
        bar_f = max(1, int(round(bar_s * S)))
        interior_steps = [
            float(np.max(np.abs(master[idx] - master[idx - 1])))
            for idx in range(bar_f, len(master) - 1, bar_f)
        ]
        interior_max = max(interior_steps) if interior_steps else 0.0
        seam_info = {
            "loop_frames": len(master),
            "seam_step_max_abs": round(seam_step, 6),
            "interior_bar_max_abs": round(interior_max, 6),
        }

    loudness_info = _measure_loudness(master) if measure_loudness else None

    range_info = {
        "start_bar": start_bar_v,
        "end_bar": end_bar_v,
        "preroll_s": preroll_v,
        "start_frame": int(range_start_f),
        "end_frame": int(range_end_f),
        "start_s": round(range_start_f / S, 4),
        "end_s": round(range_end_f / S, 4),
        "frames": int(len(master)),
        "preroll_frames": int(preroll_frames),
        "render_start_frame": int(render_start_frame),
        "trimmed": bool(trim_range is not None),
    }

    receipt = {
        "song_name": song["name"],
        "song_sha256": _song_fingerprint(root, song, stems),
        "partial": bool(track_errors),
        "raw_files": raw_files,
        "tag": tag,
        "git_branch": project.current_branch(root),
        "git_commit": project.current_commit(root),
        "bpm": bpm,
        "sample_rate": S,
        "frames": int(len(master)),
        "seconds": round(len(master) / S, 4),
        "range": range_info,
        "rendered_tracks": rendered_tracks,
        "cached_tracks": cached_tracks,
        "track_stats": {
            tid: {"peak_dbfs": peak_dbfs(buf), "rms_dbfs": rms_dbfs(buf)}
            for tid, buf in stems.items()
        },
        "return_stats": {
            bid: {"peak_dbfs": peak_dbfs(buf), "rms_dbfs": rms_dbfs(buf)}
            for bid, buf in returns_out.items()
        },
        "master_peak_dbfs": peak_dbfs(master),
        "master_rms_dbfs": rms_dbfs(master),
        "master": master_info,
        "reference": reference_info,
        "loudness": loudness_info,
        "null_residual_max_abs": null_residual,
        "end_pad_256_max_abs": end_256_peak,
        "loop_seam": seam_info,
        "master_wav": str(master_wav),
        "master_flac": str(master_flac) if encode_flac else None,
    }
    if host_mode == "process":
        receipt["vst_host"] = {"mode": host_mode, "source": host_source, "timeout_s": host_timeout}
        receipt["track_errors"] = track_errors
    _publish_render(out_dir, stems, returns_out, master, receipt)
    return receipt


# ---- measured master candidates ------------------------------------------
#
# Ranking formula (lower score is better). The score is a pure function of the
# rendered measurements and the candidate's own master settings: no clock, no
# randomness. Equal scores are ordered by candidate index (the baseline is
# always index 0). Loudness-range loss is measured against the baseline
# candidate, which is the song's current master rendered normally.
#
#   target_lufs       = master.loudness_target_lufs when master.normalize is true
#                       and the value is a finite number, else no target
#   tp_ceiling_dbtp   = master.true_peak_ceiling_dbtp when the candidate has a
#                       target (null disables the penalty), else master.ceiling_db when set,
#                       else -1.0
#   tp_overshoot_db   = max(0, true_peak_dbtp - tp_ceiling_dbtp)
#   target_error_lu   = |integrated_lufs - target_lufs|, 0 when there is no target
#   lra_loss_lu       = max(0, baseline loudness range - candidate loudness range)
#   spectral_distance = mean |third-octave dB difference| to the master reference
#                       over 60 Hz .. 6 kHz, level-aligned, 0 when none is set
#
#   score = 3.0 * target_error_lu
#         + 8.0 * tp_overshoot_db
#         + 0.5 * lra_loss_lu
#         + 1.0 * spectral_distance_db
#
# When no candidate has a loudness target, ranking falls back to true-peak
# safety, loudness range and (when a reference is set) spectral distance, and
# the response says so in ranking.mode == "no_target".

MASTER_KEYS = (
    "gain_db",
    "ceiling_db",
    "tail_pad_s",
    "sidechain",
    "fx",
    "loudness_target_lufs",
    "true_peak_ceiling_dbtp",
    "normalize",
    "reference",
)
MAX_MASTER_CANDIDATES = 5
CANDIDATE_WEIGHTS = {
    "target_error": 3.0,
    "tp_overshoot": 8.0,
    "lra_loss": 0.5,
    "spectral_distance": 1.0,
}
_CANDIDATE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")


def _finite_number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{what} must be a finite number")
    return float(value)


def _clean_candidate_master(base: dict[str, Any], override: Any, where: str) -> dict[str, Any]:
    """Return the song's master with one strategy's partial overrides applied and validated."""
    out = copy.deepcopy(base)
    if override is None:
        return out
    if not isinstance(override, dict):
        raise ValueError(f"{where}: master must be an object")
    unknown = sorted(key for key in override if key not in MASTER_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown master setting '{unknown[0]}'")
    for key, value in override.items():
        if key == "normalize":
            if not isinstance(value, bool):
                raise ValueError(f"{where}: normalize must be true or false")
            out[key] = value
        elif key == "ceiling_db":
            if value is None:
                out[key] = None
            else:
                number = _finite_number(value, f"{where}: ceiling_db")
                if not -30.0 <= number <= 0.0:
                    raise ValueError(f"{where}: ceiling_db must be between -30 and 0")
                out[key] = number
        elif key == "loudness_target_lufs":
            if value is None:
                out[key] = None
            else:
                number = _finite_number(value, f"{where}: loudness_target_lufs")
                if not -60.0 <= number <= 0.0:
                    raise ValueError(f"{where}: loudness_target_lufs must be between -60 and 0")
                out[key] = number
        elif key == "true_peak_ceiling_dbtp":
            if value is None:
                out[key] = None
            else:
                number = _finite_number(value, f"{where}: true_peak_ceiling_dbtp")
                if not -30.0 <= number <= 0.0:
                    raise ValueError(f"{where}: true_peak_ceiling_dbtp must be between -30 and 0")
                out[key] = number
        elif key == "gain_db":
            number = _finite_number(value, f"{where}: gain_db")
            if not -60.0 <= number <= 12.0:
                raise ValueError(f"{where}: gain_db must be between -60 and 12")
            out[key] = number
        elif key == "tail_pad_s":
            number = _finite_number(value, f"{where}: tail_pad_s")
            if not 0.0 <= number <= 30.0:
                raise ValueError(f"{where}: tail_pad_s must be between 0 and 30")
            out[key] = number
        elif key == "sidechain":
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"{where}: sidechain must be null or an object")
            out[key] = copy.deepcopy(value)
        elif key == "fx":
            if not isinstance(value, list) or any(not isinstance(stage, dict) for stage in value):
                raise ValueError(f"{where}: fx must be a list of effect stages")
            out[key] = copy.deepcopy(value)
        elif key == "reference":
            if value is not None:
                if not isinstance(value, dict) or not isinstance(value.get("path"), str) or not value["path"].strip():
                    raise ValueError(f"{where}: reference must be null or an object with a path")
            out[key] = copy.deepcopy(value)
    return out


def _default_candidate_strategies(song_master: dict[str, Any]) -> list[dict[str, Any]]:
    """The default set: the baseline plus target and true-peak ceiling variations (at most five)."""
    def number_or(value: Any, fallback: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return fallback
        return float(value)

    target = max(-58.0, min(-2.0, number_or(song_master.get("loudness_target_lufs"), -14.0)))
    ceiling = max(-29.0, min(0.0, number_or(song_master.get("true_peak_ceiling_dbtp"), -1.0)))
    louder = min(0.0, target + 2.0)
    quieter = max(-60.0, target - 2.0)
    headroom = max(-30.0, ceiling - 1.0)

    def fmt(value: float) -> str:
        return f"{value:g}"

    return [
        {"id": "baseline", "label": "Current master (baseline)", "master": {}},
        {
            "id": "target",
            "label": f"Normalized to {fmt(target)} LUFS at {fmt(ceiling)} dBTP",
            "master": {"normalize": True, "loudness_target_lufs": target, "true_peak_ceiling_dbtp": ceiling},
        },
        {
            "id": "louder",
            "label": f"Louder: {fmt(louder)} LUFS at {fmt(ceiling)} dBTP",
            "master": {"normalize": True, "loudness_target_lufs": louder, "true_peak_ceiling_dbtp": ceiling},
        },
        {
            "id": "dynamic",
            "label": f"More dynamic: {fmt(quieter)} LUFS at {fmt(ceiling)} dBTP",
            "master": {"normalize": True, "loudness_target_lufs": quieter, "true_peak_ceiling_dbtp": ceiling},
        },
        {
            "id": "headroom",
            "label": f"Extra true-peak headroom: {fmt(target)} LUFS at {fmt(headroom)} dBTP",
            "master": {"normalize": True, "loudness_target_lufs": target, "true_peak_ceiling_dbtp": headroom},
        },
    ]


def _effective_target(master: dict[str, Any]) -> float | None:
    """The loudness target a candidate actually normalises to, or None."""
    if not bool(master.get("normalize", False)):
        return None
    raw = master.get("loudness_target_lufs")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        return None
    return float(raw)


def _candidate_tp_ceiling(master: dict[str, Any]) -> float | None:
    """The true-peak ceiling a candidate is expected to stay under, in dBTP."""
    if _effective_target(master) is not None:
        raw = master.get("true_peak_ceiling_dbtp", -1.0)
        if raw is None:
            return None
    else:
        raw = master.get("ceiling_db")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        return -1.0
    return float(raw)


def _stereo_correlation(audio: np.ndarray) -> float:
    if audio.ndim != 2 or audio.shape[1] < 2 or len(audio) == 0:
        return 0.0
    left = audio[:, 0].astype(np.float64)
    right = audio[:, 1].astype(np.float64)
    left = left - float(np.mean(left))
    right = right - float(np.mean(right))
    denom = float(np.sqrt(float(np.sum(left * left)) * float(np.sum(right * right))))
    if not math.isfinite(denom) or denom <= 1e-12:
        return 0.0
    value = float(np.sum(left * right) / denom)
    if not math.isfinite(value):
        return 0.0
    return round(max(-1.0, min(1.0, value)), 4)


def _spectral_distance_db(audio: np.ndarray, reference: np.ndarray) -> float:
    """Mean |third-octave dB difference| to the reference over 60 Hz .. 6 kHz, level-aligned."""
    n = min(len(audio), len(reference))
    if n <= 0:
        return 0.0
    centres, mix_db = compare.thirds(np.asarray(audio[:n], dtype=np.float64))
    _, ref_db = compare.thirds(np.asarray(reference[:n], dtype=np.float64))
    diff = mix_db - ref_db
    sel = (centres >= 60.0) & (centres <= 6000.0)
    diff = diff - float(np.median(diff[sel]))
    value = float(np.mean(np.abs(diff[sel])))
    return round(value, 3) if math.isfinite(value) else 0.0


def _candidate_measurements(audio: np.ndarray, reference: np.ndarray | None) -> dict[str, Any]:
    measured = compare.loudness(audio)

    def finite(value: Any, fallback: float, digits: int = 3) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return fallback
        return round(number, digits) if math.isfinite(number) else fallback

    lufs = finite(measured.get("lufs"), -120.0)
    return {
        "integrated_lufs": lufs,
        "loudness_range_lu": finite(measured.get("lra"), 0.0),
        "true_peak_dbtp": finite(measured.get("true_peak"), -120.0),
        "max_momentary_lufs": finite(measured.get("max_momentary", lufs), lufs),
        "max_short_term_lufs": finite(measured.get("max_short_term", lufs), lufs),
        "peak_dbfs": peak_dbfs(audio),
        "rms_dbfs": rms_dbfs(audio),
        "stereo_correlation": _stereo_correlation(audio),
        "spectral_distance_db": _spectral_distance_db(audio, reference) if reference is not None else None,
    }


def _score_candidate(measurements: dict[str, Any], master: dict[str, Any], baseline_lra: float) -> dict[str, Any]:
    target = _effective_target(master)
    tp_ceiling = _candidate_tp_ceiling(master)
    tp_overshoot = 0.0 if tp_ceiling is None else round(max(0.0, float(measurements["true_peak_dbtp"]) - tp_ceiling), 3)
    lra_loss = round(max(0.0, float(baseline_lra) - float(measurements["loudness_range_lu"])), 3)
    target_error = None if target is None else round(abs(float(measurements["integrated_lufs"]) - target), 3)
    spectral = measurements.get("spectral_distance_db")
    spectral_term = round(abs(float(spectral)), 3) if spectral is not None else 0.0
    weights = CANDIDATE_WEIGHTS
    target_cost = round(weights["target_error"] * (0.0 if target_error is None else target_error), 4)
    tp_cost = round(weights["tp_overshoot"] * tp_overshoot, 4)
    lra_cost = round(weights["lra_loss"] * lra_loss, 4)
    spectral_cost = round(weights["spectral_distance"] * spectral_term, 4)
    total = round(target_cost + tp_cost + lra_cost + spectral_cost, 4)
    return {
        "total": total,
        "lower_is_better": True,
        "mode": "targeted" if target is not None else "no_target",
        "components": {
            "target_lufs": target,
            "target_error_lu": target_error,
            "target_error_cost": target_cost,
            "tp_ceiling_dbtp": None if tp_ceiling is None else round(tp_ceiling, 3),
            "tp_overshoot_db": tp_overshoot,
            "tp_overshoot_cost": tp_cost,
            "lra_baseline_lu": round(float(baseline_lra), 3),
            "lra_loss_lu": lra_loss,
            "lra_loss_cost": lra_cost,
            "spectral_distance_db": spectral,
            "spectral_distance_cost": spectral_cost,
        },
        "weights": dict(weights),
    }


def rank_master_candidates(entries: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score and rank candidate entries (id, index, master, measurements, ...); lower score wins.

    The score is the documented formula above: a pure, deterministic function of
    the measurements and the candidate's own master. Equal totals are ordered by
    candidate index. Returns (ranked candidates with rank 1..n, ranking summary).
    """
    if not entries:
        raise ValueError("at least one master candidate is required")
    baseline = next((entry for entry in entries if entry.get("id") == "baseline"), entries[0])
    baseline_lra = float(baseline["measurements"]["loudness_range_lu"])
    scored: list[dict[str, Any]] = []
    for position, entry in enumerate(entries):
        item = dict(entry)
        item["index"] = int(entry.get("index", position))
        item["score"] = _score_candidate(entry["measurements"], entry.get("master") or {}, baseline_lra)
        scored.append(item)
    targeted = any(item["score"]["mode"] == "targeted" for item in scored)
    has_reference = any(item["measurements"].get("spectral_distance_db") is not None for item in scored)
    scored.sort(key=lambda item: (item["score"]["total"], item["index"]))
    for rank, item in enumerate(scored, start=1):
        item["rank"] = rank
    weights = CANDIDATE_WEIGHTS
    terms = []
    if targeted:
        terms.append(f"{weights['target_error']:g} * target_error_lu")
    terms.extend(
        [
            f"{weights['tp_overshoot']:g} * tp_overshoot_db",
            f"{weights['lra_loss']:g} * lra_loss_lu",
            f"{weights['spectral_distance']:g} * spectral_distance_db",
        ]
    )
    reference_note = " and spectral distance to the reference" if has_reference else ""
    if targeted:
        message = (
            "Lower score is better. Candidates are ranked by how closely they hit the loudness target "
            f"and true-peak ceiling without wasting loudness range{reference_note}. "
            "Equal scores are ordered by candidate index (the baseline is index 0)."
        )
    else:
        message = (
            "No loudness target is set on any candidate: candidates are ranked by true-peak safety "
            f"and loudness range{reference_note}. "
            "Equal scores are ordered by candidate index (the baseline is index 0)."
        )
    ranking = {
        "mode": "targeted" if targeted else "no_target",
        "lower_is_better": True,
        "tie_break": "candidate index (the baseline is index 0)",
        "formula": "score = " + " + ".join(terms),
        "weights": dict(weights),
        "components": {
            "target_error_lu": "|integrated_lufs - target_lufs| for candidates that normalize to a loudness target; 0 otherwise",
            "tp_overshoot_db": "max(0, true_peak_dbtp - tp_ceiling_dbtp); the ceiling is true_peak_ceiling_dbtp when the candidate normalizes to a target (null -> -1.0), otherwise ceiling_db when set, otherwise -1.0",
            "lra_loss_lu": "max(0, baseline loudness_range_lu - candidate loudness_range_lu)",
            "spectral_distance_db": "mean |third-octave dB difference| to the master reference over 60 Hz .. 6 kHz, level-aligned; 0 when no reference is set",
        },
        "has_target": targeted,
        "has_reference": has_reference,
        "baseline": {"id": str(baseline.get("id")), "index": int(baseline.get("index", 0)), "loudness_range_lu": round(baseline_lra, 3)},
        "message": message,
    }
    return scored, ranking


def master_candidates_path(song_dir: Path, tag: str = "studio") -> Path:
    root = Path(song_dir).resolve()
    return root / "renders" / _render_name(str(tag)) / "master_candidates.json"


def load_master_candidates(song_dir: Path, tag: str = "studio") -> dict[str, Any]:
    """Read the last ranked master-candidate set for a tag without rendering."""
    path = master_candidates_path(song_dir, tag)
    if not path.is_file():
        raise FileNotFoundError(f"No master candidates have been ranked for tag '{tag}'")
    data = json.loads(path.read_text(encoding="utf-8"))
    for candidate in data["candidates"]:
        directory = path.parent.parent / _render_name(candidate["tag"])
        if ((directory / ".publishing").exists()
                or project.file_sha256(directory / "render_receipt.json") != candidate.get("receipt_sha256")
                or project.file_sha256(directory / "master.wav") != candidate.get("master_sha256")):
            raise FileNotFoundError(f"Master candidates for '{tag}' are stale. Rank them again.")
    return data


def _write_candidates_json(path: Path, data: dict[str, Any]) -> None:
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def render_master_candidates(
    song_dir: Path,
    tag: str = "studio",
    strategies: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Render several master variants of one song, measure each, rank them and store the set.

    Returns the ranked candidates (best first). Each carries id, label, the exact
    master settings used, measurements, and a score with its components. The
    baseline is always included at index 0 and is rendered with no override, so
    its master.wav is byte-identical to a normal render of the song under the tag.
    Candidate renders live under renders/<tag> (baseline) and
    renders/<tag>-c<index> (variations); the ranked set is stored in
    renders/<tag>/master_candidates.json for load_master_candidates().
    """
    root = Path(song_dir).resolve()
    song = project.load_song(root)
    project.verify_locks(root)
    tag = _render_name(str(tag))
    if len(tag) > 72:
        raise ValueError("tag must be at most 72 characters")
    song_master = copy.deepcopy(song.get("master") or {})
    if not isinstance(song_master, dict):
        raise ValueError("song master must be an object")

    if strategies is None:
        raw_strategies: list[Any] = _default_candidate_strategies(song_master)
    else:
        if isinstance(strategies, (str, bytes)) or not isinstance(strategies, (list, tuple)):
            raise ValueError("strategies must be a list of candidate strategies")
        raw_strategies = list(strategies)

    baseline_master = copy.deepcopy(song_master)
    baseline_key = json.dumps(baseline_master, sort_keys=True)
    entries: list[dict[str, Any]] = [
        {"id": "baseline", "index": 0, "label": "Current master (baseline)", "master": baseline_master}
    ]
    seen_ids = {"baseline"}
    seen_masters = {baseline_key}
    for position, raw in enumerate(raw_strategies, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"strategy #{position} must be an object")
        unknown = sorted(key for key in raw if key not in ("id", "label", "master"))
        if unknown:
            raise ValueError(f"strategy #{position}: unknown setting '{unknown[0]}'")
        sid = raw.get("id", f"candidate-{position}")
        if not isinstance(sid, str) or not _CANDIDATE_ID.match(sid):
            raise ValueError(f"strategy #{position}: id must match [A-Za-z0-9][A-Za-z0-9._-]{{0,39}}")
        master = _clean_candidate_master(song_master, raw.get("master"), f"strategy '{sid}'")
        key = json.dumps(master, sort_keys=True)
        if sid == "baseline":
            if key != baseline_key:
                raise ValueError("strategy 'baseline' cannot change the current master")
            continue
        if sid in seen_ids:
            raise ValueError(f"duplicate candidate id '{sid}'")
        if key in seen_masters:
            continue
        label = raw.get("label", sid)
        if not isinstance(label, str) or not label.strip() or len(label) > 120:
            raise ValueError(f"strategy '{sid}': label must be a non-empty string up to 120 characters")
        seen_ids.add(sid)
        seen_masters.add(key)
        entries.append({"id": sid, "index": len(entries), "label": label.strip(), "master": master})
    if len(entries) > MAX_MASTER_CANDIDATES:
        raise ValueError(
            f"at most {MAX_MASTER_CANDIDATES} master candidates are allowed, including the baseline"
        )

    reference_cache: dict[Path, np.ndarray] = {}

    def reference_audio(master: dict[str, Any], frames: int) -> np.ndarray | None:
        cfg = master.get("reference")
        if not isinstance(cfg, dict) or not cfg.get("path"):
            return None
        ref_path = Path(str(cfg["path"]))
        if not ref_path.is_absolute():
            ref_path = project.resolve_song_asset(root, str(cfg["path"]))
        if not ref_path.is_file():
            raise FileNotFoundError(f"Reference audio not found: {ref_path}")
        if ref_path not in reference_cache:
            reference_cache[ref_path] = np.asarray(compare.decode(ref_path, 0.0, None), dtype=np.float64)
        return reference_cache[ref_path][:frames]

    built: list[dict[str, Any]] = []
    for entry in entries:
        index = int(entry["index"])
        candidate_tag = tag if index == 0 else f"{tag}-c{index}"
        # The baseline is a normal render: no override at all, so its master.wav
        # is byte-identical to render_song(song_dir, tag=tag).
        receipt = render_song(
            root,
            tag=candidate_tag,
            use_cache=True,
            encode_flac=False,
            measure_loudness=False,
            master_override=None if index == 0 else entry["master"],
            final=True,
        )
        master_path = Path(receipt["master_wav"])
        audio, sample_rate = sf.read(str(master_path), always_2d=True, dtype="float32")
        if sample_rate != S:
            raise RuntimeError(f"Unexpected sample rate {sample_rate} in {master_path}")
        offset = receipt["range"]["start_frame"]
        reference = reference_audio(entry["master"], offset + len(audio))
        if reference is not None:
            reference = reference[offset:]
        built.append(
            {
                "id": entry["id"],
                "index": index,
                "label": entry["label"],
                "tag": candidate_tag,
                "master": copy.deepcopy(entry["master"]),
                "master_wav": str(master_path),
                "master_sha256": project.file_sha256(master_path),
                "receipt_sha256": project.file_sha256(master_path.with_name("render_receipt.json")),
                "measurements": _candidate_measurements(np.asarray(audio, dtype=np.float32), reference),
            }
        )

    ranked, ranking = rank_master_candidates(built)
    payload = {"tag": tag, "ranking": ranking, "candidates": ranked}
    _write_candidates_json(master_candidates_path(root, tag), payload)
    return ranked


def export_dawproject(song_dir: Path, out_zip: Path, tag: str = "latest") -> Path:
    root = Path(song_dir).resolve()
    song = project.load_song(root)
    files = _export_files(root, tag)

    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    meta_root = ET.Element("MetaData")
    ET.SubElement(meta_root, "Title").text = song["name"]
    ET.SubElement(meta_root, "Artist").text = "PawMusic"

    proj_root = ET.Element("Project", version="1.0")
    ET.SubElement(proj_root, "Application", name="PawMusic", version="1.0")
    transport = ET.SubElement(proj_root, "Transport")
    ET.SubElement(
        transport, "Tempo", unit="bpm", value=str(song["bpm"]), id="tempo"
    )
    ts = song.get("time_signature", [4, 4])
    ET.SubElement(
        transport, "TimeSignature", numerator=str(ts[0]), denominator=str(ts[1]), id="timesig"
    )
    structure = ET.SubElement(proj_root, "Structure")
    arrangement = ET.SubElement(proj_root, "Arrangement", id="arrangement")
    lanes = ET.SubElement(arrangement, "Lanes")

    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for tid, stem_wav in files.items():
            track = song["tracks"].get(tid, {}) if stem_wav.parent.name == "stems" else {}
            content_type = "notes audio" if track.get("kind") == "midi" else "audio"
            tr_el = ET.SubElement(
                structure,
                "Track",
                id=f"tr_{tid}",
                name=tid,
                contentType=content_type,
                loaded="true",
            )
            ET.SubElement(
                tr_el,
                "Channel",
                id=f"ch_{tid}",
                role="regular",
                audioChannels="2",
            )
            if track.get("kind") == "midi":
                src = project.resolve_song_asset(root, track["source"])
                if src.is_file():
                    zf.write(src, f"midi/{tid}.mid")
            arc_wav = f"audio/{tid}.wav"
            zf.write(stem_wav, arc_wav)
            tr_lanes = ET.SubElement(lanes, "Lanes", track=f"tr_{tid}")
            clips_el = ET.SubElement(tr_lanes, "Clips", timeUnit="seconds")
            duration = str(sf.info(stem_wav).duration)
            clip = ET.SubElement(clips_el, "Clip", time="0", duration=duration, name=tid)
            audio = ET.SubElement(clip, "Audio", sampleRate=str(S), channels="2", duration=duration)
            ET.SubElement(audio, "File", path=arc_wav)

        ET.indent(meta_root)
        ET.indent(proj_root)
        zf.writestr("metadata.xml", ET.tostring(meta_root, encoding="utf-8", xml_declaration=True))
        zf.writestr("project.xml", ET.tostring(proj_root, encoding="utf-8", xml_declaration=True))

    return out_zip


def export_mmp(song_dir: Path, out_mmp: Path, tag: str = "latest") -> Path:
    import rack

    root = Path(song_dir).resolve()
    song = project.load_song(root)
    files = _export_files(root, tag)
    seconds = max(sf.info(p).duration for p in files.values())
    out_mmp = Path(out_mmp)
    out_mmp.parent.mkdir(parents=True, exist_ok=True)
    rack.session(files, out_mmp, seconds, int(round(song["bpm"])))
    return out_mmp


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PawMusic headless DAW engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("render")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--tag", default="latest")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--no-flac", action="store_true")
    p.add_argument("--no-loudness", action="store_true")
    p.add_argument("--start-bar", type=float, default=None)
    p.add_argument("--end-bar", type=float, default=None)
    p.add_argument("--preroll-s", type=float, default=0.0)
    p.add_argument(
        "--vst-host",
        choices=vst_host.MODES,
        default=None,
        help="Where VST3 plug-in tracks run: 'in-process' (default, documented fallback) or 'process' (one process per plug-in)",
    )
    p.add_argument(
        "--vst-host-timeout",
        type=float,
        default=None,
        help="Seconds before a hosted VST3 plug-in is stopped and its track fails (default 600; env PAWMUSIC_VST_HOST_TIMEOUT)",
    )

    p = sub.add_parser("export-dawproject")
    p.add_argument("song_dir", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tag", default="latest")

    p = sub.add_parser("export-mmp")
    p.add_argument("song_dir", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tag", default="latest")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "render":
        receipt = render_song(
            args.song_dir,
            tag=args.tag,
            use_cache=not args.no_cache,
            encode_flac=not args.no_flac,
            final=not args.no_flac,
            measure_loudness=not args.no_loudness,
            start_bar=args.start_bar,
            end_bar=args.end_bar,
            preroll_s=args.preroll_s,
            vst_host_mode=args.vst_host,
            vst_host_timeout=args.vst_host_timeout,
        )
        print(json.dumps(receipt, indent=2))
    elif args.cmd == "export-dawproject":
        print(export_dawproject(args.song_dir, args.output, tag=args.tag))
    elif args.cmd == "export-mmp":
        print(export_mmp(args.song_dir, args.output, tag=args.tag))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
