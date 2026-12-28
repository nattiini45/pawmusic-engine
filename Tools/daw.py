"""Headless 48 kHz stereo DAW engine for PawMusic.

Renders canonical ``song.json`` projects (MIDI + direct audio stems + parallel
returns + breakpoint automation + sidechain + loop seams) using pure DSP synths,
PawMusic VST3/SFZ instruments, and built-in FX — with content-addressed track
caching, lock verification, 24-bit FLAC mastering, and render receipts.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
import contextvars
import copy
from dataclasses import dataclass
import dataclasses
import hashlib
from itertools import islice
import json
import math
import os
import platform
import re
import shutil
import sys
from child_process import run_child
import tempfile
import time
import types
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Callable, NamedTuple

import classic_fx
import compare
import mido
import midi_ops
import numpy as np
import plugin_host
import plugin_paths
import plugin_print
import processed
import project
import resampling
import running_code
import scipy
import scratch
import soundfile as sf
import storage
import timing
import vst_host
from scipy import fft as sp_fft, ndimage, signal

S = 48000
BLOCK = 64
FX_BLOCK = 64

# Bump when the code that renders a stem changes, so a stem cached by an older
# build is re-rendered instead of replayed. The source fingerprint below does
# this automatically; the epoch stays as an explicit override.
ENGINE_CACHE_EPOCH = 1

# Engine types whose stem is rendered through a hosted plug-in (plugin_host):
# vst3 (daw.py and vst_host.py), paw (perform.play) and guitar (guitar.print_lead).
HOSTED_ENGINE_TYPES = ("vst3", "paw", "guitar")


def _chain_has(chain: Any, *keys: str) -> bool:
    """Whether a track's effect chain (stages, or a chain name) may use one of these stage kinds."""
    return isinstance(chain, str) or any(isinstance(stage, dict) and any(k in stage for k in keys) for stage in chain)

# Tests point this at a copy of the sources to prove the fingerprint is content.
_ENGINE_SOURCE_DIR: Path | None = None


_MODULE_FILE_REF = re.compile(r"[\"']((?:[\w.\-]+[\\/])*)([A-Za-z_]\w*)\.py[\"']")
_IMPORT_LINE = re.compile(r"^[ \t]*(import|from)[ \t]+([^\n#]+)", re.M)
_DYNAMIC_IMPORT = re.compile(r"(?:import_module|__import__)\(\s*[\"']([A-Za-z_][\w.]*)[\"']")


def _read_source(path: Path) -> bytes | None:
    """Read a module, or None when the OS refuses; the caller still covers it."""
    try:
        return path.read_bytes()
    except OSError:
        return None


def _import_names(source: str) -> list[str]:
    """Every module a source imports; a leading dot marks a relative import."""
    names: list[str] = []
    for kind, rest in _IMPORT_LINE.findall(source):
        rest = rest.strip()
        if kind == "import":
            names.extend(item.strip().split(" as ")[0].strip() for item in rest.split(","))
        elif " import " in rest:
            module, imported = rest.split(" import ", 1)
            module = module.strip()
            if module.startswith("."):
                dots = len(module) - len(module.lstrip("."))
                sub = module.lstrip(".")
                if sub:
                    names.append("." * dots + sub)
                else:
                    names.extend(
                        "." * dots + item.strip().split(" as ")[0].strip()
                        for item in imported.split(",")
                    )
            else:
                names.append(module)
    names.extend(_DYNAMIC_IMPORT.findall(source))
    return [name for name in names if name and name != "*"]


def _module_paths(base: Path, dotted: str) -> list[Path]:
    """Candidate files for a dotted module name; identifiers only, so no traversal."""
    parts = [part for part in dotted.split(".") if part]
    if not parts or any(not re.fullmatch(r"[A-Za-z_]\w*", part) for part in parts):
        return []
    return [base.joinpath(*parts[:-1], parts[-1] + ".py"), base.joinpath(*parts, "__init__.py")]


def _engine_source_files() -> list[Path]:
    """daw.py and every local module it imports, directly or through another.

    A module newly imported by the render path is covered without editing a list,
    which is what a manual version constant cannot promise.
    """
    folder = _ENGINE_SOURCE_DIR or Path(__file__).resolve().parent
    seen: set[Path] = set()
    queue = [folder / "daw.py"]
    while queue:
        path = queue.pop()
        # storage.py only keeps and returns finished files; it makes no sound.
        if path in seen or not path.is_file() or path.name == "storage.py":
            continue
        seen.add(path)
        data = _read_source(path)
        if data is None:
            continue  # unreadable: still covered, by its stat in the digest
        source = data.decode("utf-8", "replace")
        candidates: list[Path] = []
        for name in _import_names(source):
            if name.startswith("."):
                dots = len(name) - len(name.lstrip("."))
                base = path.parent
                for _ in range(dots - 1):
                    base = base.parent
                candidates.extend(_module_paths(base, name.lstrip(".")))
            else:
                candidates.extend(_module_paths(folder, name))
        # A render path can also spawn a module as a child process instead of
        # importing it, so follow every local module the source names as a file.
        for prefix, name in _MODULE_FILE_REF.findall(source):
            parts = [part for part in re.split(r"[\\/]", prefix) if part]
            if any(not re.fullmatch(r"[A-Za-z_][\w.\-]*", part) for part in parts):
                continue
            candidates.append(folder.joinpath(*parts, name + ".py"))
        for candidate in candidates:
            if candidate not in seen and candidate.is_relative_to(folder):
                queue.append(candidate)
    return sorted(seen)


def _canonical(const: object) -> str:
    """A repr that does not depend on the interpreter's hash seed.

    A set literal compiles to a frozenset constant, and repr() of a set of strings
    follows string hashing, which Python randomises per process. Sorting the
    canonical form of the members makes the digest identical in every process.
    """
    if isinstance(const, (set, frozenset)):
        return "{" + ",".join(sorted(_canonical(item) for item in const)) + "}"
    if isinstance(const, tuple):
        return "(" + ",".join(_canonical(item) for item in const) + ")"
    return repr(const)


def _code_digest(code: types.CodeType, digest: "hashlib._Hash") -> None:
    """Hash what a code object does, not where it sits in the file.

    Line numbers and the filename are left out, so reformatting and moving code
    do not invalidate a stem; bytecode, constants and names are all included, so
    any change in behaviour does. Comments never reach a code object at all.
    """
    digest.update(code.co_code)
    digest.update(getattr(code, "co_exceptiontable", b""))
    digest.update(
        repr(
            (
                code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
                code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
                code.co_flags, code.co_stacksize,
            )
        ).encode("utf-8", "replace")
    )
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            _code_digest(const, digest)
        else:
            digest.update(_canonical(const).encode("utf-8", "replace") + b"\0")


def _source_digest(data: bytes, name: str) -> bytes:
    """Digest compiled code; fall back to the bytes when a module cannot compile."""
    try:
        code = compile(data, name, "exec")
    except (SyntaxError, ValueError, TypeError):
        return b"bytes:" + hashlib.sha256(data).digest()
    digest = hashlib.sha256()
    digest.update(b"code:")
    _code_digest(code, digest)
    return digest.digest()


def _engine_source_signature(folder: Path) -> tuple | None:
    """Stat every module in the folder: any edit or new file changes this."""
    try:
        return tuple(
            sorted(
                (p.name, p.stat().st_mtime_ns, p.stat().st_ctime_ns, p.stat().st_size, p.stat().st_ino)
                for p in folder.rglob("*.py")
            )
        )
    except OSError:
        return None


_ENGINE_SOURCE_CACHE: dict[str, tuple] = {}


def _engine_source_hash() -> str:
    """Fingerprint the stem-producing code, so an edit invalidates cached stems.

    This is the guard that cannot be forgotten: it needs no version bump, and a
    module newly imported by daw.py is covered without touching a list. It is taken
    once, when this module is loaded: a process that stays open while PawMusic is
    updated keeps rendering with the code it loaded, and must say so in its keys.
    _ENGINE_SOURCE_DIR names another folder, which is read as it is now.
    """
    if _ENGINE_SOURCE_DIR is None:
        return _LOADED_SOURCE_HASH
    return _folder_source_hash(_ENGINE_SOURCE_DIR)


def _folder_source_hash(folder: Path) -> str:
    """The digest of a module folder, memoised on its signature."""
    signature = _engine_source_signature(folder)
    cached = _ENGINE_SOURCE_CACHE.get(str(folder))
    if signature is not None and cached and cached[0] == signature:
        return cached[1]
    digest = hashlib.sha256()
    unreadable = False
    for path in _engine_source_files():
        data = _read_source(path)
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        if data is None:
            # Never a silent constant: a denied file contributes its identity and
            # stat, and the digest is not memoised while anything is unreadable.
            unreadable = True
            try:
                st = path.stat()
                marker = repr((st.st_mtime_ns, st.st_size, st.st_ino)).encode("utf-8", "replace")
            except OSError:
                marker = b"nostat"
            digest.update(b"unreadable:" + marker)
        else:
            digest.update(_source_digest(data, path.name))
    result = digest.hexdigest()
    if signature is not None and not unreadable:
        _ENGINE_SOURCE_CACHE[str(folder)] = (signature, result)
    return result


_LOADED_SOURCE_HASH = _folder_source_hash(Path(__file__).resolve().parent)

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


def _drum_hit_s(pitch: int) -> float:
    """How long a built-in drum hit sounds, whatever the length of its note."""
    return 0.65 if pitch in (46, 49, 57) else 0.35


def _instrument_song(song_dir: Path) -> dict[str, Any]:
    """The song a track is rendered from: the saved one, or the one a host holds in memory."""
    try:
        import native_tools
    except ImportError:
        load = project.load_song
    else:
        load = native_tools.current_song
    try:
        return load(song_dir)
    except FileNotFoundError:
        return {}


def _current_instrument(song_dir: Path, engine: dict[str, Any]) -> bool:
    """Whether a track's instrument plays its current version. A built-in one plays it in the sound core;
    a copy of the engine without the core keeps the version here."""
    if not project.has_versions(engine):
        return False
    if engine.get("type") != "paw":
        try:
            import core_host  # noqa: F401
        except ImportError:
            return False
    return project.current_instrument(_instrument_song(song_dir), engine)


def _release_s(synth_name: str, params: dict[str, Any]) -> float:
    """How long a built-in synth note keeps sounding after its note-off."""
    return float(params.get("release_s", 0.35 if synth_name == "pad" else 0.14))


def _synth_drum_hit(pitch: int, vel: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + pitch)
    amp = (vel / 127.0) ** 1.3
    dur = _drum_hit_s(pitch)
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


def _pluck_original(buf: np.ndarray, n_samples: int, damp: float) -> np.ndarray:
    """Whole-sample loop. Songs without a stored tuning were made with it, so it never changes."""
    period = len(buf)
    out = np.zeros(n_samples, dtype=np.float32)
    idx = 0
    prev = 0.0
    for i in range(n_samples):
        cur = float(buf[idx])
        out[i] = cur
        nxt = damp * 0.5 * (cur + prev)
        prev = cur
        buf[idx] = nxt
        idx = (idx + 1) % period
    return out


def _pluck_tuned(buf: np.ndarray, n_samples: int, damp: float, freq: float) -> np.ndarray:
    """The same string with a fraction of a sample added by a first-order allpass.

    The coefficient gives the exact phase delay at the fundamental. The two-point
    average adds half a sample, so the delay line and allpass make up the rest.
    """
    delay = S / max(20.0, freq)
    w = 2.0 * math.pi * freq / S
    whole = max(1, int(math.floor(delay - 1.0)))
    frac = delay - 0.5 - whole
    t = math.tan(w * (1.0 - frac) / 2.0)
    den = math.sin(w) - t * math.cos(w)
    a = (1.0 - frac) / (1.0 + frac) if abs(den) < 1e-15 else t / den
    size = whole + 2
    ring = np.zeros(size, dtype=np.float32)
    out = np.zeros(n_samples, dtype=np.float32)
    half = damp * 0.5
    passed = 0.0
    idx = 0
    for i in range(n_samples):
        v = a * (float(ring[(idx + 2) % size]) - passed) + float(ring[(idx + 1) % size])
        x = float(buf[i]) if i < len(buf) else half * (v + passed)
        out[i] = x
        ring[idx] = x
        passed = v
        idx = (idx + 1) % size
    return out


def _karplus_strong(
    freq: float, n_samples: int, vel_norm: float, rng: np.random.Generator, tuned: bool = False
) -> np.ndarray:
    period = max(2, int(round(S / max(20.0, freq))))
    buf = rng.uniform(-1.0, 1.0, period).astype(np.float32)
    buf -= float(np.mean(buf))
    damp = 0.9965 - 0.0025 * min(1.0, freq / 900.0)
    out = _pluck_tuned(buf, n_samples, damp, freq) if tuned else _pluck_original(buf, n_samples, damp)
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

        rel_s = _release_s(synth_name, params)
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
            stereo = _karplus_strong(
                _midi_hz(n.pitch), note_len, vel_norm, rng, tuned=project.pluck_is_tuned(params)
            )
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
        elif c.kind == "program_change":
            msgs.append(
                mido.Message("program_change", channel=c.channel, program=int(c.program or 0), time=t)
            )
    for n in doc.notes:
        t0 = n.start_beat * sec_per_beat
        t1 = (n.start_beat + n.dur_beat) * sec_per_beat
        msgs.append(mido.Message("note_on", channel=n.channel, note=n.pitch, velocity=n.velocity, time=t0))
        msgs.append(mido.Message("note_off", channel=n.channel, note=n.pitch, velocity=0, time=t1))
    msgs.sort(key=lambda m: m.time)
    return msgs


def _load_audio_stereo_48k(path: Path, cache_dir: Path | None = None) -> np.ndarray:
    """A source as stereo float32 at 48 kHz.

    With cache_dir, a source at another rate is converted once and kept there,
    keyed on its content and the converting code, so later renders read it back.
    """
    cached = None
    # One open file, so what is hashed is what is decoded, whatever is saved under the name meanwhile.
    with path.open("rb") as handle:
        info = sf.info(handle) if cache_dir is not None else None
        if info is not None and info.samplerate != S:
            expected = -(-info.frames * S // info.samplerate)
            handle.seek(0)
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
            key = "\0".join((digest, _engine_source_hash(), scipy.__version__, np.__version__))
            cached = cache_dir / f"source48_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:24]}.wav"
            if cached.is_file():
                x = _read_cache(cached)  # a damaged entry is converted again below
                if x is not None and x.shape == (expected, 2) and np.isfinite(x).all():
                    try:
                        os.utime(cached)
                    except OSError:
                        pass  # another render pruned it, and the audio is already read
                    return np.ascontiguousarray(x)
        handle.seek(0)
        with sf.SoundFile(handle) as f:
            if f.samplerate == S:
                x = f.read(dtype="float32", always_2d=True)
            else:
                x = _convert_stereo_48k(f)
        if cached is not None:
            # A file saved into while it was read is not the one that was hashed, and may be neither take.
            handle.seek(0)
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise RuntimeError(f"{path.name} changed while it was read; render again")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    if cached is not None and not running_code.changed():
        _write_wav_atomic(cached, x, cache=True)
    return x


def _convert_stereo_48k(f: sf.SoundFile) -> np.ndarray:
    """The first two channels of an open source at 48 kHz in float32, converted block by block."""
    used = min(f.channels, 2)
    parts = (x[:, :used] for x in f.blocks(blocksize=resampling.READ_FRAMES, dtype="float32", always_2d=True))
    out = np.empty((-(-f.frames * S // f.samplerate), used), dtype=np.float32)
    at = 0
    for y in resampling.convert_blocks(parts, f.samplerate, used):
        if at + len(y) > len(out):
            out = np.concatenate((out[:at], np.empty((len(y), used), np.float32)))
        out[at : at + len(y)] = y
        at += len(y)
    return out[:at]


# Formats soundfile seeks in to the exact sample.
_SEEKABLE = ("WAV", "WAVEX", "RF64", "W64", "FLAC", "AIFF")


class _Excerpts:
    """A clip's own recording, of which only the stretches a clip plays are read. It answers len()
    and slicing like the (frames, 2) array `_load_audio_stereo_48k` gives, with the same samples."""

    def __init__(self, path: Path, cache_dir: Path | None):
        self.path, self.cache_dir = path, cache_dir
        info = sf.info(str(path))
        self._direct = info.samplerate == S and info.format in _SEEKABLE
        self._whole = None if self._direct else _load_audio_stereo_48k(path, cache_dir)
        self.frames = info.frames if self._direct else len(self._whole)

    def __len__(self) -> int:
        return self.frames

    def whole(self) -> np.ndarray:
        """All of it, for what works on the whole recording (a repair)."""
        return self._whole if self._whole is not None else _load_audio_stereo_48k(self.path, self.cache_dir)

    def __getitem__(self, span: slice) -> np.ndarray:
        if self._whole is not None:
            return self._whole[span]
        first, stop, _ = span.indices(self.frames)
        with sf.SoundFile(str(self.path)) as f:
            f.seek(first)
            x = f.read(max(0, stop - first), dtype="float32", always_2d=True)
        return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else np.ascontiguousarray(x[:, :2])


class ClipRecordings:
    """What each clip of a track plays: the track's recording, or the clip's own.

    `track_audio` is the track's recording, or a function that reads it when a clip first asks."""

    def __init__(self, root: Path, track_audio, cache_dir: Path | None):
        self.root, self.track_audio, self.cache_dir = Path(root), track_audio, cache_dir
        self._own: dict[str, _Excerpts] = {}

    def __call__(self, clip: dict[str, Any]):
        name = clip.get("source")
        if not name:
            if callable(self.track_audio):
                self.track_audio = self.track_audio()
            return self.track_audio
        if name not in self._own:
            self._own[name] = _Excerpts(project.resolve_song_asset(self.root, name), self.cache_dir)
        return self._own[name]


def _clip_timing(track: dict[str, Any], bpm: float) -> dict[str, Any] | None:
    """Validated timebase settings of an audio track, or None when nothing is beat-locked.

    ``timebase`` "seconds" (the default) keeps a clip at its recorded speed.
    "beats" locks it to the song grid: audio recorded at ``source_bpm`` is
    warped to the song tempo at its original pitch.
    """
    clips = track.get("clips") or []
    base = track.get("timebase", "seconds")
    names = [base, *(c.get("timebase", base) for c in clips if isinstance(c, dict))]
    for name in names:
        if name not in timing.TIMEBASES:
            raise ValueError(f"Track '{track.get('id')}' timebase must be one of {timing.TIMEBASES}")
    mode = track.get("warp_mode", timing.DEFAULT_WARP_MODE)
    if mode not in timing.WARP_MODES:
        raise ValueError(f"Track '{track.get('id')}' warp_mode must be one of {timing.WARP_MODES}")
    if "beats" not in names:
        return None
    etype = (track.get("engine") or {}).get("type", "audio" if track.get("kind") == "stem" else "synth")
    if track.get("kind") != "stem" and etype != "audio":
        raise ValueError(f"Track '{track.get('id')}' is not audio; only audio clips can be beat-locked")
    source_bpm = timing.check_bpm(track.get("source_bpm"), f"Track '{track.get('id')}' source_bpm")
    return {
        "timebase": base,
        "source_bpm": source_bpm,
        "warp_mode": mode,
        "tempo": timing.TempoMap.constant(bpm),
        "bpm": float(bpm),
    }


def recorded_bpm(clip: dict[str, Any], clip_timing: dict[str, Any]) -> float:
    """The tempo a clip's recording was made at: its own where it says so, else the track's."""
    return clip_timing["source_bpm"] if "source_bpm" not in clip else timing.check_bpm(clip["source_bpm"], "A clip's source_bpm")


def _clip_source(
    src_audio: np.ndarray,
    clip: dict[str, Any],
    bar_s: float,
    clip_timing: dict[str, Any] | None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None] | None:
    """The trimmed source audio of a clip and, when it is beat-locked, its warp anchors."""
    trim_s = float(clip.get("trim_start_s", 0.0))
    trim_e = clip.get("trim_end_s")
    s_idx = max(0, int(round(trim_s * S)))
    e_idx = len(src_audio) if trim_e is None else min(len(src_audio), int(round(float(trim_e) * S)))
    if e_idx <= s_idx:
        return None
    seg = src_audio[s_idx:e_idx]
    if clip_timing is None or clip.get("timebase", clip_timing["timebase"]) != "beats":
        return seg, None
    start_beat = float(clip.get("start_bar", 0.0)) * bar_s * clip_timing["bpm"] / 60.0
    anchors = timing.beat_locked_anchors(clip_timing["tempo"], start_beat, len(seg), recorded_bpm(clip, clip_timing), S)
    return seg, anchors


def _clip_segment(
    src_audio: np.ndarray,
    clip: dict[str, Any],
    bar_s: float,
    clip_timing: dict[str, Any] | None,
) -> np.ndarray | None:
    """The trimmed clip audio at song speed, before fades and gain."""
    found = _clip_source(src_audio, clip, bar_s, clip_timing)
    if found is None:
        return None
    seg, anchors = found
    if anchors is None:
        return seg
    return timing.warp(seg, *anchors, S, clip_timing["warp_mode"])


# A clip holding any of these was edited in the clip view and is played by the sound core.
CLIP_EDIT_KEYS = ("edit", "fade_in_shape", "fade_out_shape", "level", "words", "tune", "notes", "stretch", "harmonies", "pitch_line", "stretch_line", "repair", "method")


def _clips_edited(clips) -> bool:
    return any(isinstance(c, dict) and any(k in c for k in CLIP_EDIT_KEYS) for c in clips or [])


def _clip_audio():
    try:
        import clip_audio
    except ImportError:
        raise RuntimeError("This song has edited clips, which this copy of the engine doesn't include.") from None
    _core_host()
    return clip_audio


def _repaired(src_audio: np.ndarray, clip: dict[str, Any], cache_dir: Path | None) -> np.ndarray:
    """The recording as the clip's repair steps leave it. ``cache_dir`` is the song's .paw_cache."""
    if not clip.get("repair"):
        return src_audio
    src_audio = _whole(src_audio)
    try:
        import repair_steps
    except ImportError:
        raise RuntimeError("This song has repaired clips, which this copy of the engine doesn't include.") from None
    _core_host()
    other = None if cache_dir is None else repair_steps.other_in(Path(cache_dir).parent)
    return repair_steps.source(src_audio, clip, cache_dir, other=other)


def _whole(audio) -> np.ndarray:
    """A recording as one array, where an excerpt reader may stand for it."""
    return audio.whole() if isinstance(audio, _Excerpts) else audio


def _repair_sources(song_dir: Path, track: dict[str, Any], digest=None) -> dict[str, str]:
    """The other tracks a track's repair steps listen to, by their recordings."""
    names = sorted({
        step["from"] for clip in track.get("clips") or [] if isinstance(clip, dict)
        for step in clip.get("repair") or [] if step.get("from") and step.get("on", True)
    })
    if not names:
        return {}
    tracks = _native_tools().current_song(song_dir)["tracks"]
    return {
        name: (digest or project.file_sha256)(project.resolve_song_asset(song_dir, tracks[name]["source"])) if name in tracks else "missing"
        for name in names
    }


def _place_clips(
    src_audio: np.ndarray,
    clips: list[dict[str, Any]] | None,
    bar_s: float,
    total_frames: int,
    start_frame: int = 0,
    clip_timing: dict[str, Any] | None = None,
    cache_dir: Path | None = None,
    quarter_s: float | None = None,
    recording: Callable[[dict[str, Any]], Any] | None = None,
) -> np.ndarray:
    """`recording` gives what a clip plays; without it every clip plays `src_audio`."""
    recording = recording or (lambda clip: src_audio)
    if _clips_edited(clips):
        return _clip_audio().place(
            clips, lambda clip: _clip_source(_repaired(recording(clip), clip, cache_dir), clip, bar_s, clip_timing), bar_s, total_frames, start_frame,
            clip_timing, cache_dir,
            quarter_s=quarter_s,
        )
    out = np.zeros((total_frames, 2), dtype=np.float32)
    if not clips and clip_timing is not None:
        clips = [{"start_bar": 0.0}]
    if not clips:
        src_off = max(0, int(start_frame))
        n = min(total_frames, max(0, len(src_audio) - src_off))
        if n > 0:
            out[:n] = src_audio[src_off : src_off + n]
        return out
    for clip in clips:
        start_bar = float(clip.get("start_bar", 0.0))
        seg = _clip_segment(recording(clip), clip, bar_s, clip_timing)
        if seg is None:
            continue
        seg = seg.copy()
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

    The wrapped stage stays constructible and inspectable so chain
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


def _resolve_fx_stages(spec: str | list[dict[str, Any]], *, in_host: bool = False, clock: Any = None) -> list[Any]:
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
            vst_stages = perform.stages({"stages": [stage_spec]}, **({"clock": clock} if clock else {}))
            if bypassed:
                built.extend(_BypassedStage(inner) for inner in vst_stages)
            else:
                built.extend(vst_stages)
        else:
            instance = classic_fx.stage(st["fx"], {k: v for k, v in st.items() if k not in ("fx", "bypass")})
            built.append(_BypassedStage(instance) if bypassed else instance)
    return built


def _apply_fx_stages(audio: np.ndarray, stages: list[Any], start_frame: int = 0) -> np.ndarray:
    if not stages:
        return audio
    y = np.ascontiguousarray(audio.T, dtype=np.float32)
    for st in stages:
        y = _process_stage(st, y, reset=True, start=start_frame)
    return np.ascontiguousarray(y.T, dtype=np.float32)


def _is_told(stage) -> bool:
    """Whether a stage is a plug-in that is told the song (and so has its delay removed)."""
    return not isinstance(stage, _BypassedStage) and isinstance(getattr(stage, "clock", None), plugin_host.Clock)


def _process_stage(stage, block, *, reset, automated=False, start=0):
    # An effect takes the shorter dimension for the channels.
    frames = block.shape[1]
    padded = np.pad(block, ((0, 0), (0, 3 - frames))) if frames < 3 else block
    result = stage(padded, S, reset=reset, **({"start": start} if _is_told(stage) else {}))
    if result.shape != padded.shape:
        mode = "block automation" if automated else "fixed-length processing"
        raise ValueError(f"{type(stage).__name__} buffers audio and cannot support {mode}")
    return result[:, :frames]


def _automation_value(points: list[list[float]], bar_s: float, frame: float) -> float:
    pts = sorted(((float(b), float(v)) for b, v in points), key=lambda x: x[0])
    xs = np.array([b * bar_s * S for b, _ in pts], dtype=np.float64)
    ys = np.array([v for _, v in pts], dtype=np.float64)
    return float(np.interp(float(frame), xs, ys))


# What a plug-in hears again before a stretch that is printed on its own, after its delay changed.
TIMED_LEAD = 750 * FX_BLOCK


def _timed_automated(stage, y: np.ndarray, set_knobs: Callable[[int], None], start: int) -> np.ndarray:
    """An automated plug-in that is told the song, over (2, frames) with its delay removed.

    A control can change the delay. The output of one pass would then have a hole or repeat itself
    there, so each stretch with one delay is printed again with that delay, led in by what came
    before it, and fed on until the whole stretch has come out.
    """
    frames = y.shape[1]

    def feed(pos: int, knobs_at: int, reset: bool):
        set_knobs(knobs_at)
        block = np.ascontiguousarray(y[:, pos : pos + FX_BLOCK])
        return stage.stream(block, S, start=start + pos, reset=reset, flush=pos + block.shape[1] >= frames)

    pieces, delays = [], []
    for pos in range(0, frames, FX_BLOCK):
        piece, delay = feed(pos, pos, pos == 0)
        pieces.append(piece)
        delays.append(delay)
    if len(set(delays)) == 1:
        return np.ascontiguousarray(np.concatenate(pieces, axis=1)[:, delays[0] : delays[0] + frames])
    out = np.zeros_like(y)
    first = 0
    while first < frames:
        delay = delays[first // FX_BLOCK]
        end = first
        while end < frames and delays[end // FX_BLOCK] == delay:
            end += FX_BLOCK
        end = min(end, frames)
        lead = max(0, first - TIMED_LEAD)
        last = (end - 1) // FX_BLOCK * FX_BLOCK
        heard = [feed(pos, min(max(pos, first), last), pos == lead)[0]
                 for pos in range(lead, min(frames, end + delay), FX_BLOCK)]
        out[:, first:end] = np.concatenate(heard, axis=1)[:, first - lead + delay : end - lead + delay]
        first = end
    return out


def _apply_fx_stages_automated(
    audio: np.ndarray,
    stages: list[Any],
    fx_auto: list[dict[str, Any]] | None,
    bar_s: float,
    start_frame: int = 0,
    clock_start: int | None = None,
) -> np.ndarray:
    """Apply stages, segmenting only stages whose parameters are automated.

    Segmented blocks carry plugin state (reset only on the first block), so a
    reverb or delay keeps its tail across block boundaries. Stages without
    automation stay on the original whole-buffer path.
    """
    told_from = start_frame if clock_start is None else clock_start
    if not fx_auto:
        return _apply_fx_stages(audio, stages, told_from)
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
        resolve = getattr(stages[stage_idx], "resolve", None) if isinstance(param, str) else None
        if callable(resolve):  # a plug-in: by the knob's fixed number, when the lane has it
            key = resolve(param, entry.get("param_id"))
        else:
            key = param if isinstance(param, str) and hasattr(stages[stage_idx], param) else None
        if key is None:
            raise ValueError(f"Effect stage {stage_idx} has no parameter {param!r}")
        entries_by_stage.setdefault(stage_idx, []).append((key, points))
    y = np.ascontiguousarray(audio.T, dtype=np.float32)
    n_frames = y.shape[1]
    if n_frames == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    for stage_idx, st in enumerate(stages):
        if isinstance(st, _BypassedStage):
            continue
        entries = entries_by_stage.get(stage_idx)
        if not entries:
            y = _process_stage(st, y, reset=True, start=told_from)
            continue

        def set_knobs(pos: int) -> None:
            mid_frame = start_frame + pos + min(FX_BLOCK, n_frames - pos) // 2
            for param, points in entries:
                if points:
                    value = _automation_value(points, bar_s, mid_frame)
                    if not math.isfinite(value):
                        raise ValueError(f"Non-finite fx automation value for stage {stage_idx} parameter {param!r}")
                    if callable(getattr(st, "set_value", None)):
                        st.set_value(param, value)
                    else:
                        setattr(st, param, value)

        if _is_told(st):
            y = _timed_automated(st, y, set_knobs, told_from)
            continue
        pieces: list[np.ndarray] = []
        for pos in range(0, n_frames, FX_BLOCK):
            block = np.ascontiguousarray(y[:, pos : pos + FX_BLOCK])
            set_knobs(pos)
            pieces.append(_process_stage(st, block, reset=(pos == 0), automated=True))
        y = np.ascontiguousarray(np.concatenate(pieces, axis=1), dtype=np.float32)
    return np.ascontiguousarray(y.T, dtype=np.float32)


class SongTime(NamedTuple):
    """What a chain printed away from its song tells its built-in tools from project.EXPORT_SOUND on."""
    bpm: float
    time_signature: tuple[int, int]
    lanes: list | None  # the channel's tool automation
    start_frame: int  # the song frame of the first sample

    @classmethod
    def of(cls, song, channel, start_frame):
        """The time of `song` for the chain of `channel`, a track, a return or the master."""
        auto = channel.get("automation")
        ts = song.get("time_signature") or (4, 4)
        return cls(float(song["bpm"]), (int(ts[0]), int(ts[1])), auto.get("fx") if isinstance(auto, dict) else None, int(start_frame))

    @property
    def bar_s(self) -> float:
        return project.bar_and_beat_seconds(self.bpm, self.time_signature)[0]


# Returns and the master printed their tools with one second to a 4/4 bar before project.EXPORT_SOUND.
_UNTOLD_BAR_S = 1.0


def _apply_bus_fx(audio, chain, song, channel, start_frame, *, isolated):
    """A return's or the master's chain, printed over audio that starts at song frame `start_frame`."""
    return _apply_fx(audio, _marked(chain, song), None, _UNTOLD_BAR_S, 0, isolated=isolated,
                     song_time=SongTime.of(song, channel, start_frame), **_channel_clock(song, channel, start_frame))


def _apply_fx(audio, spec, fx_auto=None, bar_s=None, start_frame=0, *, isolated=False, song_time=None, clock=None,
              clock_start=None):
    """Route path-based chains through the effect host, including automation.

    `fx_auto`, `bar_s` and `start_frame` are what stages from before project.EXPORT_SOUND are told,
    `song_time` what later built-in tools are told instead.

    clock: what the chain's plug-ins are told on a channel that prints the new way, and clock_start the
    song frame of the first sample when that is not start_frame.
    """
    import perform

    told = {} if clock is None else {"clock_start": start_frame if clock_start is None else clock_start}

    if isinstance(spec, str):
        spec = BUILTIN_CHAINS[spec] if spec in BUILTIN_CHAINS else perform.preset("chains", spec)["stages"]
    if _has_native(spec):
        def current(stage):
            return song_time is not None and stage.get("sound", 1) >= project.EXPORT_SOUND

        native_tools = _native_tools()
        runs = native_tools.segments(spec, fx_auto, current)
        by_song = native_tools.segments(spec, song_time.lanes if song_time else None, current)
        for (native, stages, lanes), (_, _, song_lanes) in zip(runs, by_song):
            if not native:
                audio = _apply_fx(audio, stages, lanes, bar_s, start_frame, isolated=isolated, song_time=song_time,
                                  clock=clock, clock_start=clock_start)
            elif current(stages[0]):
                audio = _apply_native(audio, stages, song_lanes, song_time.bar_s, song_time.start_frame,
                                      {"bpm": song_time.bpm, "time_signature": list(song_time.time_signature)})
            else:
                audio = _apply_native(audio, stages, lanes, bar_s, start_frame, {})
        return audio
    if perform.needs_host({"stages": spec}) or (isolated and any("vst" in stage for stage in spec)):
        if clock is not None:
            told["clock"] = dataclasses.asdict(clock)
        return perform.run_host({
            "stages": spec,
            "daw": {"fx_auto": fx_auto, "bar_s": bar_s, "start_frame": start_frame, **told},
        }, audio)
    stages = _resolve_fx_stages(spec, **({} if clock is None else {"clock": clock}))
    return _apply_fx_stages_automated(audio, stages, fx_auto, bar_s, start_frame, **told)


def _built_in_stages(chain) -> list[dict]:
    """The stages of a chain, or of a named chain, that name a built-in effect (not a plug-in or a paw: tool)."""
    import perform

    if isinstance(chain, str):
        chain = BUILTIN_CHAINS[chain] if chain in BUILTIN_CHAINS else perform.preset("chains", chain)["stages"]
    return [s for s in chain if isinstance(s, dict) and "fx" in s and not str(s["fx"]).startswith("paw:")]


def _has_native(chain) -> bool:
    return isinstance(chain, list) and any(
        isinstance(s, dict) and str(s.get("fx", "")).startswith("paw:") for s in chain
    )


def _core_host():
    try:
        import core_host
    except ImportError:
        raise RuntimeError("This song uses PawMusic's built-in tools, which this copy of the engine doesn't include.") from None
    return core_host


def _level_store(root, song, names: dict) -> tuple:
    """Where this song's automatic levels are kept; `names` maps kind to {name: stem file}."""
    core_host = _core_host()
    import levels

    stems = [(kind, name, file) for kind, files in names.items() for name, file in files.items()]
    heard = levels.heard(song, stems, _key_sources(song))
    # What the tools are handed besides the song: recordings and notes can change under the same name.
    native = _native_tools()
    if native.needs_data(song):
        try:
            song = dict(song, held_files={where: native.data_hashes(Path(root), song, chain) for where, chain in native.chains(song)})
        except (OSError, ValueError):
            pass  # The render then says which file is missing.
    return root, levels.name_for(core_host.core_sha256(), song, heard)


def _keep_levels_as(root, song, measured: dict, played: dict) -> None:
    """Keep the levels a looped render measured on the whole stems under the names of the
    loop-cut stems too, which Live plays: the two sound the same up to the loop's end."""
    import levels

    found = levels.load(root, _level_store(root, song, {"track": measured})[1])
    if found is not None:
        levels.save(root, _level_store(root, song, {"track": played})[1], found)


def _native_tools():
    _core_host()
    import native_tools

    return native_tools


def _marked(chain, song):
    """native_tools.marked for a chain of `song`, which is the song or its folder."""
    if not _has_native(chain):
        return chain
    native = _native_tools()
    return native.marked(chain, song if isinstance(song, dict) else lambda: native.current_song(song))


def _printed_track(track):
    return _native_tools().printed_track(track) if _has_native(track.get("fx")) else track


def _apply_native(audio, stages, lanes, bar_s, start_frame, timing):
    """Run native stages over one signal through the core, delay removed. The core hears nothing of the
    song but what is passed here: the bar length, `timing` (tempo and metre) and the automation."""
    if bar_s is None:
        raise ValueError("A chain with built-in tools needs the song's bar length")
    stages, meter = _native_tools().carry_notes(stages)
    song = {**meter, **timing, "bar_seconds": bar_s, "tracks": {"chain": {"fx": stages, "automation": {"fx": lanes}}}}
    outputs, _ = _core_host().render(
        song, {("track", "chain"): np.ascontiguousarray(audio, dtype=np.float32)}, int(start_frame), len(audio),
        kinds=("post",), origin=int(start_frame),
    )
    return outputs[("post", "chain")]


def _live_native_tracks(song: dict) -> list[str]:
    """Tracks whose chain ends in native tools, which the core runs after the stem."""
    out = []
    for tid, track in (song.get("tracks") or {}).items():
        chain = track.get("fx")
        if _has_native(chain) and _native_tools().live_start(chain) < len(chain):
            out.append(tid)
    return out


def _key_sources(song: dict) -> set[str]:
    """Tracks that native tools listen to, or are linked with, which must be heard even when muted."""
    found: set[str] = set()
    tracks = song.get("tracks") or {}
    linked = [tid for tid, t in tracks.items() if any(isinstance(s, dict) and s.get("link") for s in (t.get("fx") if isinstance(t.get("fx"), list) else []))]
    sidechain = (song.get("master") or {}).get("sidechain")
    if isinstance(sidechain, dict) and isinstance(sidechain.get("key_track"), str):
        found.add(sidechain["key_track"])

    def walk(value):
        if isinstance(value, dict):
            if value.get("link") and isinstance(value.get("fx"), str):
                found.update(linked)
            key = value.get("key")
            if isinstance(key, dict):
                for source in key.get("from") or [key]:
                    if isinstance(source, dict) and isinstance(source.get("track"), str):
                        found.add(source["track"])
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk([t.get("fx") for t in tracks.values()])
    walk([r.get("chain") for r in (song.get("returns") or {}).values()])
    walk((song.get("master") or {}).get("fx"))
    return found


def _whole_mix(song: dict) -> bool:
    """Whether the song's mix runs in the core, as Live plays it. The core decides
    from the same song; a song without built-in tools never needs it."""
    master = song.get("master") or {}
    chains = [t.get("fx") for t in (song.get("tracks") or {}).values()]
    chains += [r.get("chain") for r in (song.get("returns") or {}).values()]
    chains.append(master.get("fx"))
    if master.get("mix") != "core" and not any(_has_native(c) for c in chains):
        return False
    return bool(_core_host().Core().load(song)["whole_mix"])


# Frames a range is rendered past its end, for the core's limiter to see what follows: more than it delays by.
CEILING_AHEAD = 2048


def _has_core() -> bool:
    try:
        _core_host()
    except RuntimeError:
        return False
    return True


def _ceiling_held(before: np.ndarray, after: np.ndarray) -> dict:
    """What the ceiling did: the frames it changed, and the most it took off the highest sample of 10 ms."""
    changed = int(np.count_nonzero((before != after).any(axis=1)))
    if not changed:
        return {"reduced_frames": 0, "max_reduction_db": 0.0}
    starts = np.arange(0, len(before), S // 100)
    went, came = (np.maximum.reduceat(np.abs(x).max(axis=1), starts) for x in (before, after))
    loud = went > 1e-3
    down = 20.0 * np.log10(went[loud] / np.maximum(came[loud], 1e-12))
    return {"reduced_frames": changed, "max_reduction_db": max(0.0, float(down.max(initial=0.0)))}


def _ceiling_in_core(audio: np.ndarray, song: dict) -> np.ndarray:
    """The song's own ceiling on a mix made outside the core: the core's limiter alone, which is what ends
    a mix in the core too."""
    master = song.get("master") or {}
    only = {"sound": project.sound_of(song), "tracks": {"mix": {}}, "master": {"mix": "core"} | {
        key: master[key] for key in ("limiter", "ceiling_db", "low_end") if master.get(key) is not None}}
    outputs, _ = _core_host().render(only, {("track", "mix"): np.ascontiguousarray(audio, dtype=np.float32)},
                                     0, len(audio), kinds=("master",))
    return outputs[("master", "Master")]


def ceiling_stage(song: dict, whole: bool) -> dict:
    """What ends the export of the song: `none` without a ceiling; `core_limiter` with what it does with low
    notes, in a whole mix (`whole`) or behind a mix made outside the core; the older `true_peak` limiter; else
    the limiter the song names."""
    master = song.get("master") or {}
    if master.get("ceiling_db") is None:
        return {"stage": "none"}
    mode = _master_limiter(master)
    if mode != "true_peak":
        return {"stage": mode}
    if not whole and not (project.ceiling_in_core(song) and _has_core()):
        return {"stage": "true_peak"}
    way = master.get("low_end") or ("kick_rounded" if project.sound_of(song) >= 3 else "earlier")
    return {"stage": "core_limiter", "low_end": way}


def export_ceiling(root: Path, song: dict) -> dict:
    """`ceiling_stage` of a song as it is saved, for a player that has to end the mix as the export does."""
    # Only a mix whose ceiling would otherwise be the older limiter needs the core asked where it runs.
    whole = False
    if not project.ceiling_in_core(song):
        with _native_tools().song_data(root) if _has_core() else contextlib.nullcontext():
            whole = _whole_mix(song)
    return ceiling_stage(song, whole)


def _channel_clock(song: dict, channel: dict, start: int) -> dict:
    """The clock arguments of _apply_fx for a return or the master that prints the new way."""
    clock = plugin_print.clock(song, channel)
    return {"clock": clock, "clock_start": start} if clock else {}


def _render_whole_mix(root, cache_dir, song, bpm, bar_s, timeline_frames, loop_end, *, use_cache, host_mode, host_timeout, cut=False):
    """Tracks, faders, sends, returns, side-chain, master chain and limiter in the
    core, from the printed stems, over the whole timeline."""
    core_host = _core_host()
    tracks = song.get("tracks") or {}
    returns = song.get("returns") or {}
    any_solo = any(bool(t.get("solo")) for t in tracks.values())
    active = [tid for tid, t in tracks.items() if not t.get("mute") and (not any_solo or t.get("solo"))]
    needed = set(active) | (_key_sources(song) & set(tracks))
    sent: set[str] = set()
    for tid in active:
        auto = tracks[tid].get("automation")
        buses = set(tracks[tid].get("sends") or {})
        buses |= {name for name, points in ((auto.get("sends") if isinstance(auto, dict) else None) or {}).items() if points}
        for bus in buses:
            if bus not in returns:
                raise KeyError(f"Track '{tid}' sends to unknown return bus '{bus}'")
        sent |= buses
    sources: dict[tuple[str, str], Any] = {}
    out: dict[str, Any] = {"raw_files": {}, "raw_returns": {}, "cached": [], "rendered": [], "errors": {}, "warnings": []}
    opened = []
    try:
        for tid, track in tracks.items():
            if tid not in needed:
                continue
            try:
                _raw, name, hit = _cached_raw_track(
                    root, cache_dir, tid, _printed_track(track), bpm, bar_s, timeline_frames, 0, timeline_frames,
                    use_cache=use_cache, host_mode=host_mode, host_timeout=host_timeout, loop_end=loop_end, cut=cut,
                )
            except Exception as exc:
                if not (isinstance(exc, _TRACK_ERRORS) and _host_failure_is_partial(track, host_mode)):
                    exc.failed_tracks = {tid: _track_reason(root, track, exc)}
                    raise
                out["errors"][tid] = _track_reason(root, track, exc)
                continue
            out["cached" if hit else "rendered"].append(tid)
            out["raw_files"][tid] = name
            source = core_host.WavSource(cache_dir / name)
            opened.append(source)
            sources[("track", tid)] = source
        # A return with plug-in effects can't run in the core: take what the tracks
        # send it, process that here, and feed it back.
        engine = core_host.Core()
        layout = engine.load(song)
        printed = [i["name"] for i in layout["inputs"] if i["kind"] == "return" and i["name"] in sent]
        # The published stems, returns and master, each a whole timeline of float32 stereo, and as
        # much again for the working files of a render in one piece, should the parts not fit.
        processed.reserve(2 * (len(tracks) + len(returns) + 2) * timeline_frames * 8)

        def print_return(bus, send, key=None):
            wet = _printed_return(root, song, bus, send, key, isolated=host_mode == "process")
            sources[("return", bus)] = wet
            # Live's core takes the same printed sound.
            name = f"{bus}_return_{hashlib.sha256(np.ascontiguousarray(wet)).hexdigest()[:16]}.wav"
            if _read_cache(cache_dir / name) is None:
                _write_wav_atomic(cache_dir / name, wet, cache=True)
            out["raw_returns"][bus] = name
            return wet

        def store():
            return _level_store(root, song, {"track": out["raw_files"], "return": out["raw_returns"]})

        def store_name():
            return store()[1]

        mixed, full = None, False
        if use_cache and not out["errors"]:
            import native_mix

            try:
                mixed = native_mix.render(engine, song, sources, timeline_frames, (root, store_name), _engine_source_hash(),
                                          _render_workers(), printed=printed, print_return=print_return)
            except processed.NoRoom:
                full = True
        if mixed is None:
            # The unsplit render, from the start: nothing a part printed counts.
            for bus in printed:
                sources.pop(("return", bus), None)
            out["raw_returns"].clear()
            if full:
                processed.forget()
                out["warnings"].append("The disk has too little room to keep the parts of this mix, so the next "
                                       "export works everything out again. Free some space to change that.")
            if printed:
                buses, _ = core_host.render(song, sources, 0, timeline_frames, kinds=("send",), store=_level_store(root, song, {"track": out["raw_files"]}))
                for bus in printed:
                    print_return(bus, buses[("send", bus)])
            mixed = core_host.render(song, sources, 0, timeline_frames, kinds=("master", "track", "return"), store=store())
        outputs, receipt = mixed
    finally:
        for source in opened:
            source.close()
    out["stems"] = {tid: outputs[("track", tid)] for tid in active if tid in out["raw_files"]}
    out["returns"] = {bus: outputs[("return", bus)] for bus in returns if bus in sent}
    out["master"] = outputs[("master", "Master")]
    out["receipt"] = dict(receipt, whole_mix=True)
    return out


def _printed_return(root, song, bus, send, key, *, isolated):
    """What a return with plug-in effects makes of `send`, at the return's level. `key` names the sound of
    `send`; with it the print is kept and the same send through the same effects is not printed again."""
    spec = song["returns"][bus]
    gain_db = float(spec.get("gain_db", 0.0))
    name = None
    if key is not None:
        at = SongTime.of(song, spec, 0)
        clock = plugin_print.clock(song, spec)
        name = processed.digest(["printed return", key, len(send), _marked(spec["chain"], song),
                                 _raw_dependencies({"engine": {}, "fx": spec["chain"]}), gain_db,
                                 [at.bpm, list(at.time_signature), at.lanes, at.bar_s], song.get("sound"),
                                 clock and dataclasses.asdict(clock),
                                 _engine_source_hash(), platform.system(), platform.machine(),
                                 scipy.__version__, np.__version__])
        saved = processed.load(root, name, len(send), (1,), "printed")
        if saved:
            return saved[1][0]
    wet = _apply_bus_fx(send, spec["chain"], song, spec, 0, isolated=isolated)
    wet = np.ascontiguousarray(wet * db_to_lin(gain_db), dtype=np.float32)
    if name is not None:
        kept = processed.save(root, name, {}, [wet], "printed")
        if kept:
            return kept[0]
    return wet


def _run_native_tracks(root, cache_dir, song, active, bpm, bar_s, timeline_frames, *, use_cache, host_mode, host_timeout,
                       loop_end=None):
    """Every heard track after its live native tools, over the whole song.

    Returns ({track: (timeline_frames, 2)}, receipt, {track: cached stem}). The core
    starts at the top of the song, so a range preview matches the full export. With
    `loop_end`, the stems are cut there.
    """
    core_host = _core_host()
    tracks = song.get("tracks") or {}
    needed = set(active) | (_key_sources(song) & set(tracks))
    sources, stems, opened = {}, {}, []
    try:
        for tid in tracks:
            if tid not in needed:
                continue
            _raw, name, _hit = _cached_raw_track(
                root, cache_dir, tid, _printed_track(tracks[tid]), bpm, bar_s, timeline_frames, 0, timeline_frames,
                use_cache=use_cache, host_mode=host_mode, host_timeout=host_timeout, loop_end=loop_end,
                cut=loop_end is not None,
            )
            stems[tid] = name
            source = core_host.WavSource(cache_dir / name)
            opened.append(source)
            sources[("track", tid)] = source
        outputs, receipt = core_host.render(song, sources, 0, timeline_frames, kinds=("post",), store=_level_store(root, song, {"track": stems}))
    finally:
        for source in opened:
            source.close()
    return {tid: audio for (_kind, tid), audio in outputs.items() if tid in needed}, receipt, stems


#: The fade that ends a recording at the loop end.
_LOOP_CUT_FADE = round(0.005 * S)


def _held_past_loop_end(tid, count: int) -> None:
    if count:
        vst_host.warn(f"Track '{tid}': {count} note{'s' if count > 1 else ''} held past the loop end "
                      f"end{'' if count > 1 else 's'} there.")


def _cut_recording(buf: np.ndarray, at: int, tid) -> np.ndarray:
    """`buf` ending at frame `at`, the loop end, with a short fade; what the effects do with it rings on."""
    at = max(0, min(len(buf), at))
    past = buf[at:]
    if not past.size or not np.any(past):
        return buf
    if float(np.max(np.abs(past))) > 10.0 ** (AUDIBLE_DBFS / 20.0):
        vst_host.warn(f"Track '{tid}': the recording goes on past the loop end and is cut there. To let it sound "
                      "over the loop's start, set \"At the loop end\" (beside the loop bars) to \"Ring over into "
                      "the start\".")
    buf = np.array(buf, dtype=np.float32)
    fade = min(at, _LOOP_CUT_FADE)
    buf[at - fade : at] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    buf[at:] = 0.0
    return buf


def _print_guitar(src_path: Path, loop_end: int | None, cut: str | None = None) -> np.ndarray:
    """The whole print of a guitar job, without the notes at or past the loop end. With `cut`, the
    track's name, a note held past it ends there."""
    import guitar

    job = json.loads(src_path.read_text(encoding="utf-8"))
    if loop_end is not None:
        job["notes"] = [note for note in job["notes"] if guitar.n(note[0]) < loop_end]
        if cut is not None:
            held = [note for note in job["notes"] if guitar.n(note[0] + note[2]) > loop_end]
            _held_past_loop_end(cut, len(held))
            for note in held:
                note[2] = max(0.15, loop_end / S - note[0])  # the shortest note a guitar job takes
        if not job["notes"]:
            return np.zeros((0, 2), dtype=np.float32)  # print_lead requires a note
    with tempfile.TemporaryDirectory() as tmp:
        parts = guitar.print_lead(folder=Path(tmp) / "g", **job)
        return np.ascontiguousarray(sum(parts.values()), dtype=np.float32)


def _pedals_down(controls: list[Any]) -> list[tuple[int, int]]:
    """The (channel, track) pairs whose sustain pedal is still down after these control events."""
    values = {}
    for c in controls:
        if c.kind == "control_change" and c.control == 64:
            values[c.channel, c.track] = c.value
    return [pair for pair, value in values.items() if value >= 64]


def _loop_print_key(src_path: Path, etype: str, cutoff: int, bpm: float, cut: bool) -> tuple:
    """Equal for two loop cutoffs whose prints are the same: a cutoff matters only through what it takes away."""
    if etype == "guitar":
        import guitar

        notes = json.loads(src_path.read_text(encoding="utf-8"))["notes"]
        before = [note for note in notes if guitar.n(note[0]) < cutoff]
        held = cut and any(guitar.n(note[0] + note[2]) > cutoff for note in before)
        return len(before), cutoff if held else None
    doc = midi_ops.read_midi(src_path)
    beat = cutoff * bpm / (60 * S)
    notes = [n for n in doc.notes if n.start_beat < beat - 1e-9]
    controls = [c for c in doc.controls if c.beat < beat]
    held = cut and (any(n.start_beat + n.dur_beat > beat + 1e-9 for n in notes) or bool(_pedals_down(controls)))
    return len(notes), len(controls), cutoff if held else None


def _track_time(song_dir, track: dict[str, Any], start_frame: int) -> SongTime | None:
    """The song's time for a track's printed chain, or None for a chain without built-in tools."""
    if not _has_native(track.get("fx")):
        return None
    return SongTime.of(_native_tools().current_song(song_dir), track, start_frame)


def _play_vst3(engine, msgs, duration_s, host_mode, timeout, clock=None, origin=0) -> np.ndarray:
    """A VST3 instrument's print of the messages, (frames, 2). origin is the song frame it starts at."""
    told = {"clock": clock} if clock else {}
    if host_mode == "process":
        # The plug-in runs in a child process; see vst_host.py.
        return vst_host.run_vst3_track(engine, msgs, duration_s, timeout=timeout, **told,
                                       **({"origin": origin} if clock else {}))
    plugin = vst_host.load_configured(engine, **told)
    out = plugin(msgs, duration=duration_s, sample_rate=S, num_channels=2, buffer_size=BLOCK, reset=True,
                 **({"start": origin} if clock else {}))
    return np.ascontiguousarray(out.T, dtype=np.float32)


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
    use_cache: bool = True,
    cut: bool = False,
) -> np.ndarray:
    """`loop_end` leaves out what starts at or past it; with `cut`, nothing held or recorded goes past it."""
    if timeline_frames is None:
        timeline_frames = start_frame + render_frames
    timeline_frames = int(timeline_frames)
    start_frame = int(start_frame)
    src_path = project.resolve_song_asset(song_dir, track["source"])
    kind = track["kind"]
    engine = plugin_paths.checked_engine(track.get("engine") or {})
    etype = engine.get("type", "audio" if kind == "stem" else "synth")
    duration_s = timeline_frames / S
    clips = track.get("clips")
    clip_timing = _clip_timing(track, bpm)
    full_window = start_frame == 0 and render_frames == timeline_frames

    def _from_full(raw: np.ndarray) -> np.ndarray:
        if raw.shape[0] != timeline_frames or clips:
            placed = _place_clips(raw, clips, bar_s, timeline_frames, cache_dir=song_dir / ".paw_cache", quarter_s=60.0 / bpm)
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

    clock = plugin_print.track_clock(song_dir, track)

    def read_notes(end: int | None = loop_end):
        doc = midi_ops.read_midi(src_path)
        if end is not None:
            cutoff = end * bpm / (60 * S)
            doc.notes = [n for n in doc.notes if n.start_beat < cutoff - 1e-9]
            doc.controls = [c for c in doc.controls if c.beat < cutoff]
            if cut:
                held = [n for n in doc.notes if n.start_beat + n.dur_beat > cutoff + 1e-9]
                _held_past_loop_end(track.get("id"), len(held))
                for n in held:
                    n.dur_beat = cutoff - n.start_beat
                doc.controls += [midi_ops.ControlEvent(cutoff, "control_change", channel, part, control=64, value=0)
                                 for channel, part in _pedals_down(doc.controls)]
        return doc

    if kind == "stem" or etype == "audio":
        src_audio = _load_audio_stereo_48k(src_path, song_dir / ".paw_cache" if use_cache else None)
        recording = ClipRecordings(song_dir, src_audio, song_dir / ".paw_cache" if use_cache else None)
        if loop_end is not None and clips:
            # Match the MIDI branches: a clip that starts at or after the loop
            # end does not play, while an earlier clip keeps its wrapped tail.
            kept = [
                c for c in clips
                if int(round(float(c.get("start_bar", 0.0)) * bar_s * S)) < loop_end
            ]
            buf = (
                _place_clips(src_audio, kept, bar_s, render_frames, start_frame, clip_timing, song_dir / ".paw_cache", 60.0 / bpm, recording)
                if kept
                else np.zeros((render_frames, 2), dtype=np.float32)
            )
        else:
            buf = _place_clips(src_audio, clips, bar_s, render_frames, start_frame, clip_timing, song_dir / ".paw_cache", 60.0 / bpm, recording)
        if cut and loop_end is not None:
            buf = _cut_recording(buf, loop_end - start_frame, track.get("id"))
    elif clips and loop_end is not None and not (clock and etype == "vst3"):
        # A note's absolute onset depends on each clip's placement and trim.
        buf = np.zeros((render_frames, 2), dtype=np.float32)
        jobs = []
        for clip in clips:
            offset = round(float(clip.get("start_bar", 0)) * bar_s * S)
            if offset < loop_end:
                cutoff = loop_end - offset + round(float(clip.get("trim_start_s", 0)) * S)
                jobs.append((clip, cutoff, _loop_print_key(src_path, etype, cutoff, bpm, cut)))
        # The instrument plays once for all clips that hear the same notes; a print is kept while one needs it.
        prints: dict[tuple, np.ndarray] = {}
        for index, (clip, cutoff, key) in enumerate(jobs):
            raw = prints.pop(key, None)
            if raw is None:
                # A guitar job is placed as printed, so trim and fades see all of it.
                raw = _print_guitar(src_path, cutoff, track.get("id") if cut else None) if etype == "guitar" else _render_raw_track(
                    song_dir, dict(track, clips=[], fx=[]), bpm, bar_s, timeline_frames,
                    vst_host_mode=vst_host_mode, vst_host_timeout=vst_host_timeout, loop_end=cutoff,
                    use_cache=use_cache, cut=cut,
                )
            if any(later == key for _clip, _cutoff, later in jobs[index + 1:]):
                prints[key] = raw
            buf += _place_clips(raw, [clip], bar_s, render_frames, start_frame)
    elif etype == "synth" and _current_instrument(song_dir, engine):
        spec = {"name": engine.get("name", "pluck"), "params": engine.get("params") or {}}
        buf = _from_full(_core_host().render_instrument(spec, read_notes(), bpm, timeline_frames))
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
        song = _instrument_song(song_dir)
        defaults = project.PLUGIN_DEFAULTS.get(engine["name"], {}) if _current_instrument(song_dir, engine) else {}
        # A variant's knob that the installed build may not have yet: set where it can be, else said.
        optional = {key: params.pop(key) for key in project.PLUGIN_CHOICES.get(engine["name"], {}) if key in params}
        # Only a repeat time that follows the tempo needs the plug-in told the song.
        echo = optional.get("echo", defaults.get("echo"))
        timed = {"clock": plugin_print.song_clock(song)} if echo else {}
        if vst_host_mode == "process":
            spec = {"params": params, "defaults": defaults, "optional": optional}
            raw = vst_host.run_vst3_track(spec, msgs, duration_s, timeout=vst_host_timeout, rack_name=engine["name"],
                                          sound=project.sound_of(song, engine), **timed)
        else:
            raw = perform.play(engine["name"], msgs, duration_s, params, binary=_rack_instrument(song, engine),
                               defaults=defaults, optional=optional, **timed)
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
    elif etype == "strings":
        import string_parts

        version = 2 if _current_instrument(song_dir, engine) else 1
        raw, plan = string_parts.render(engine, read_notes(), bpm, timeline_frames, version=version)
        if plan["out_of_range"] or plan["crowded"]:
            vst_host.warn(f"Track '{track['id']}': {plan['out_of_range']} notes lie outside its strings and "
                          f"{plan['crowded']} share a string with another note of their chord.")
        buf = _from_full(raw)
    elif etype == "vst3" and clips and clock:
        # The plug-in is told where it is in the song, and each place a clip puts the notes is another.
        places: dict[int, list] = {}
        for clip in clips:
            offset = round(float(clip.get("start_bar", 0)) * clock.bar_s * S)
            if loop_end is None or offset < loop_end:
                places.setdefault(offset - round(float(clip.get("trim_start_s", 0)) * S), []).append(clip)
        buf = np.zeros((render_frames, 2), dtype=np.float32)
        for origin, placed in places.items():
            ends = [clip.get("trim_end_s") for clip in placed]
            length = timeline_frames - origin
            if None not in ends:
                length = min(length, max(round(float(end) * S) for end in ends))
            if length <= 0:
                continue
            msgs = _midi_doc_to_seconds_messages(read_notes(None if loop_end is None else loop_end - origin), bpm)
            raw = _play_vst3(engine, msgs, length / S, vst_host_mode, vst_host_timeout, clock, origin)
            buf += _place_clips(raw, placed, bar_s, render_frames, start_frame, clip_timing, song_dir / ".paw_cache", 60.0 / bpm)
    elif etype == "vst3":
        msgs = _midi_doc_to_seconds_messages(read_notes(), bpm)
        buf = _from_full(_play_vst3(engine, msgs, duration_s, vst_host_mode, vst_host_timeout, clock))
    elif etype == "guitar":
        buf = _from_full(_print_guitar(src_path, loop_end, track.get("id") if cut else None))
    else:
        raise ValueError(f"Unsupported track engine type: {etype}")

    fx_specs = _marked(track.get("fx") or [], song_dir)
    if fx_specs:
        auto = track.get("automation") or {}
        fx_auto = auto.get("fx") if isinstance(auto, dict) else None
        buf = _apply_fx(buf, fx_specs, fx_auto, bar_s, start_frame, isolated=vst_host_mode == "process",
                        song_time=_track_time(song_dir, track, start_frame), **({"clock": clock} if clock else {}))
    if not np.isfinite(buf).all():
        raise FloatingPointError(f"Non-finite audio in track '{track['id']}'")
    return buf


def _rack_instrument(song: dict[str, Any], engine: dict[str, Any]) -> Path:
    """The installed build of a PawMusic plug-in instrument that the track plays: the one of its
    sound revision (engine/CONTRACT.md, "Sound revisions"), so an older song keeps the older build."""
    return plugin_paths.rack_file(engine["name"], project.sound_of(song, engine))


def _raw_dependencies(track, song=None):
    """Include external assets which can change without a song.json edit. song says which sound
    revision the track's instrument plays by."""
    import perform

    # Validate before reading or hashing dependencies, even on a cache hit.
    engine = plugin_paths.checked_engine(track.get("engine") or {})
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
    elif kind == "strings":
        import string_parts

        deps["strings"] = string_parts.dependencies(engine)
    elif kind == "paw":
        deps["instrument"] = project.file_sha256(_rack_instrument(song or {}, engine))
        if engine.get("preset"):
            deps["preset"] = perform.preset("instruments", engine["preset"])
    elif kind == "vst3" and engine.get("path"):
        binary = Path(engine["path"])
        if binary.exists():
            deps["instrument"] = plugin_paths.plugin_sha256(binary)
    fx = track.get("fx") or []
    if isinstance(fx, str):
        fx = BUILTIN_CHAINS[fx] if fx in BUILTIN_CHAINS else perform.preset("chains", fx)["stages"]
        deps["chain"] = fx
    for stage in fx:
        if "vst_path" in stage:
            path = perform.plugin_path(stage)
        elif "vst" in stage:
            # Let the effect host report a missing plug-in as usual.
            try:
                path = perform.named_plugin_path(stage["vst"])
            except StopIteration:
                continue
            if not path.is_file():
                continue
        else:
            continue
        deps[str(path)] = plugin_paths.plugin_sha256(path)
    return deps


AUDIBLE_DBFS = -60.0
_TAIL_BLOCK = 1 << 16


def _content_past_end(
    root: Path,
    tracks: dict[str, dict[str, Any]],
    bpm: float,
    bar_s: float,
    end_frame: int,
    use_cache: bool = True,
    master: dict[str, Any] | None = None,
    returns: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Audio and notes of the given tracks that start or continue past ``end_frame``."""
    lost: dict[str, dict[str, Any]] = {}
    for tid, track in tracks.items():
        try:
            lost.update(_track_past_end(root, tid, track, bpm, bar_s, end_frame, use_cache, master or {}, returns or {}))
        except (OSError, EOFError, sf.LibsndfileError):
            continue  # an unreadable source fails, or is reported, by the render itself
    # Tails too quiet to hear one by one can be heard together: their peaks bound the sum.
    plain = [info for info in lost.values() if "peak_dbfs" in info and not info.get("level_unknown")]
    if sum(db_to_lin(info["peak_dbfs"]) for info in plain) > db_to_lin(AUDIBLE_DBFS):
        for info in plain:
            info["adds_up"] = True
    return lost


def _sounding_tracks(tracks: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The tracks a render plays, after mute and solo."""
    any_solo = any(bool(t.get("solo")) for t in tracks.values())
    return {tid: t for tid, t in tracks.items() if not t.get("mute") and (not any_solo or t.get("solo"))}


def _song_end_frame(song: dict[str, Any], bar_s: float) -> int:
    """Where a full render of an unlooped song ends: its bars plus the tail."""
    tail_pad_s = float((song.get("master") or {}).get("tail_pad_s", 2.0))
    return max(1, int(round((int(song["bars"]) * bar_s + tail_pad_s) * S)))


def _cut_warnings(truncated: dict[str, dict[str, Any]]) -> list[str]:
    warnings = []
    for tid, info in truncated.items():
        if "notes_past_end" in info:
            warnings.append(f"Track '{tid}' has {info['notes_past_end']} note(s) sounding past the song end")
        elif info.get("level_unknown"):
            warnings.append(
                f"Track '{tid}' plays {info['seconds_past_end']:.3f} s past the song end "
                "(effects, sends or master processing follow, so any signal counts)"
            )
        elif info["peak_dbfs"] > AUDIBLE_DBFS:
            warnings.append(
                f"Track '{tid}' plays {info['seconds_past_end']:.3f} s past the song end "
                f"(peak {info['peak_dbfs']:.1f} dBFS)"
            )
        elif info.get("adds_up"):
            warnings.append(
                f"Track '{tid}' plays {info['seconds_past_end']:.3f} s past the song end "
                "(quiet alone, but the tails of the tracks add up)"
            )
    return warnings


def _level_can_rise(track: dict[str, Any], master: dict[str, Any]) -> bool:
    """True when effects, sends or master processing follow the fader, so no level measured
    before them shows that a cut is silent."""
    auto = track.get("automation")
    sends = auto.get("sends") if isinstance(auto, dict) else None
    reference = master.get("reference")
    matched = isinstance(reference, dict) and reference.get("path") and reference.get("amount")
    return bool(track.get("fx") or track.get("sends") or sends or master.get("fx") or matched
                or (master.get("normalize") and master.get("loudness_target_lufs") is not None))


def _master_lift_db(master: dict[str, Any]) -> float:
    """The most the master gain and peak stage add to a level measured before them. The maximizer
    (the JUCE limiter) raises everything under its threshold by 3.75 dB minus its ceiling."""
    lift = max(0.0, float(master.get("gain_db", 0.0)))
    ceiling = master.get("ceiling_db")
    if ceiling is not None and master.get("limiter", "maximizer") == "maximizer":
        lift += max(0.0, 3.75 - float(ceiling))
    return lift


def _loudest_gain_db(track: dict[str, Any], bar_s: float, start_frame: int, end_frame: int) -> float:
    """The highest fader setting between two frames. Automation is linear between its points."""
    auto = track.get("automation")
    points = auto.get("gain_db") if isinstance(auto, dict) else None
    if not points:
        return float(track.get("gain_db", 0.0))
    pts = sorted((float(b) * bar_s * S, float(v)) for b, v in points)
    xs, ys = [x for x, _v in pts], [v for _x, v in pts]
    inside = [v for x, v in pts if start_frame < x < end_frame]
    return max([*inside, *(float(v) for v in np.interp([start_frame, end_frame], xs, ys))])


def _note_spans(etype: str, src_path: Path, bpm: float, engine: dict[str, Any]) -> list[tuple[float, float]]:
    """Each note's start and end in seconds. A built-in drum hit lasts its own length. A pad,
    or a sound with a release of its own, rings on for it; the other built-in sounds only fade
    briefly after a note-off, which counts as its end. A guitar job is already written in seconds."""
    if etype != "guitar":
        spb = 60.0 / bpm
        name = engine.get("name", "pluck")
        params = engine.get("params") or {}
        release = _release_s(name, params) if etype == "synth" and (name == "pad" or "release_s" in params) else 0.0

        def length(n) -> float:
            if etype != "synth":
                return n.dur_beat * spb
            if name == "kit" or n.channel == 9:
                return _drum_hit_s(n.pitch)
            return max(0.02, n.dur_beat * spb) + release

        return [(n.start_beat * spb, n.start_beat * spb + length(n)) for n in midi_ops.read_midi(src_path).notes]
    try:
        job = json.loads(src_path.read_text(encoding="utf-8"))
        return [(float(n[0]), float(n[0]) + float(n[2])) for n in job["notes"]]
    except (ValueError, KeyError, IndexError, TypeError):
        return []  # the guitar renderer reports an invalid job itself


def _heard_tail(track: dict[str, Any], block: np.ndarray, bar_s: float, start_frame: int) -> np.ndarray:
    """A block after the fader and panner, with a side the panner mutes at exactly zero."""
    out = _track_gain_pan(track, block, bar_s, start_frame)
    auto = track.get("automation") or {}
    pan = _automation_curve(auto.get("pan"), float(track.get("pan", 0.0)), bar_s, len(block), start_frame)
    out[pan >= 1.0, 0] = 0.0  # in float32 the panner leaves a trace there
    out[pan <= -1.0, 1] = 0.0
    return out


def _measure_fx(audio: np.ndarray, spec: Any, fx_auto: Any = None, bar_s: float | None = None, at: int = 0,
                song_time: SongTime | None = None) -> np.ndarray | None:
    """A copy of the audio through an effect chain, for measuring. None when the chain cannot run,
    which the render itself reports."""
    try:
        return _apply_fx(audio.copy(), spec, fx_auto, bar_s, at, isolated=True, song_time=song_time)
    except Exception:
        return None


def _heard_edited(root: Path, track: dict[str, Any], block: np.ndarray, bar_s: float, at: int,
                  returns: dict[str, dict[str, Any]]):
    """What a cut piece of an edited track's audio adds to the mix, as far as it can be heard from that
    piece: the track after its effects and fader, then each return it sends to."""
    auto = track.get("automation") or {}
    auto = auto if isinstance(auto, dict) else {}
    if track.get("fx"):
        through = _measure_fx(block, _marked(track["fx"], root), auto.get("fx"), bar_s, at, _track_time(root, track, at))
        block = block if through is None else through
    processed = _track_gain_pan(track, block, bar_s, at)
    yield processed
    send_auto = auto.get("sends") or {}
    sends = dict(track.get("sends") or {})
    for name, points in send_auto.items():
        if points:
            sends.setdefault(name, 0.0)
    for name, send_db in sends.items():
        bus = returns.get(name)
        if not bus:
            continue  # the render reports an unknown return
        curve = _automation_curve(send_auto.get(name), float(send_db), bar_s, len(processed), at)
        sent = processed * np.power(10.0, curve.astype(np.float64) / 20.0).astype(np.float32)[:, None]
        chain = bus["chain"]
        if _has_native(chain):
            song = _native_tools().current_song(root)
            wet = _measure_fx(sent, _marked(chain, song), None, _UNTOLD_BAR_S, 0, SongTime.of(song, bus, at))
        else:
            wet = _measure_fx(sent, chain, None, _UNTOLD_BAR_S)
        if wet is not None:
            yield wet * db_to_lin(float(bus.get("gain_db", 0.0)))


def _track_past_end(
    root: Path, tid: str, track: dict[str, Any], bpm: float, bar_s: float, end_frame: int, use_cache: bool,
    master: dict[str, Any], returns: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    src_path = project.resolve_song_asset(root, track["source"])
    etype = (track.get("engine") or {}).get("type", "audio" if track["kind"] == "stem" else "synth")
    if track["kind"] == "stem" or etype == "audio":
        clip_timing = _clip_timing(track, bpm)
        src_audio = _load_audio_stereo_48k(src_path, root / ".paw_cache" if use_cache else None)
        recording = ClipRecordings(root, src_audio, root / ".paw_cache" if use_cache else None)
        frames = 0
        if _clips_edited(track.get("clips")):
            # Edits can lengthen a clip; measure the track the core makes, two bars further on.
            placed = _place_clips(src_audio, track["clips"], bar_s, end_frame + int(round(2 * bar_s * S)), 0, clip_timing, root / ".paw_cache" if use_cache else None, 60.0 / bpm, recording)
            cut = placed[end_frame:]
            heard = np.flatnonzero(np.any(cut != 0.0, axis=1))
            if not len(heard):
                return {}
            # The track's effects and returns can be measured on the piece; what the master adds cannot.
            raised = _level_can_rise({}, master)
            lift = 1.0 if raised else db_to_lin(_master_lift_db(master))
            peak = float(np.max(np.abs(sum(_heard_edited(root, track, cut, bar_s, end_frame, returns))))) * lift
            info = {
                "seconds_past_end": round((int(heard[-1]) + 1) / S, 4),
                "peak_dbfs": math.ceil(20.0 * math.log10(max(peak, 1e-12)) * 100) / 100,
            }
            if raised and peak > 0.0:
                info["level_unknown"] = True
            return {tid: info}
        # The cut audio, summed where it would have played: clips that overlap add up.
        blocks: dict[int, np.ndarray] = {}
        for clip in track.get("clips") or [{"start_bar": 0.0}]:
            found = _clip_source(recording(clip), clip, bar_s, clip_timing)
            if found is None:
                continue
            seg, anchors = found
            length = len(seg) if anchors is None else int(round(anchors[1][-1]))
            past = int(round(float(clip.get("start_bar", 0.0)) * bar_s * S)) + length - end_frame
            if past <= 0:
                continue
            # Measure what would actually play past the end: warped, faded and gained.
            out = seg if anchors is None else timing.warp(seg, *anchors, S, clip_timing["warp_mode"])
            out = _apply_fade(out.copy(), float(clip.get("fade_in_s", 0.0)), float(clip.get("fade_out_s", 0.0)))
            tail = out[max(0, length - past) :]
            if not np.any(tail):
                continue
            frames = max(frames, past)
            tail = tail * db_to_lin(float(clip.get("gain_db", 0.0)))
            at = past - len(tail)
            while len(tail):
                index, offset = divmod(at, _TAIL_BLOCK)
                block = blocks.setdefault(index, np.zeros((_TAIL_BLOCK, 2), dtype=np.float32))
                take = min(_TAIL_BLOCK - offset, len(tail))
                block[offset : offset + take] += tail[:take]
                tail, at = tail[take:], at + take
        if not frames:
            return {}
        # A plain track is measured as it would play: after its fader, with the master gain.
        # Anything that can raise the level afterwards makes every signal count, however quiet:
        # how far it is raised is not known before the mix is made. The track's own
        # effects come before its fader and panner; without them, what those mute stays muted.
        raised = _level_can_rise(track, master)
        lift = 1.0 if raised else db_to_lin(_master_lift_db(master))
        peak = max(
            float(np.max(np.abs(
                block if track.get("fx")
                else _heard_tail(track, block, bar_s, end_frame + index * _TAIL_BLOCK) * lift
            )))
            for index, block in blocks.items()
        )
        info = {
            "seconds_past_end": round(frames / S, 4),
            # Rounded up, so a level just over a threshold still compares as over it.
            "peak_dbfs": math.ceil(20.0 * math.log10(max(peak, 1e-12)) * 100) / 100,
        }
        if raised and peak > 0.0:
            info["level_unknown"] = True
        return {tid: info}
    if track["kind"] != "midi":
        return {}
    clips = track.get("clips")
    raised = _level_can_rise(track, master)
    master_lift = _master_lift_db(master)
    # A note may peak 12 dB over full scale, and panning adds up to 3 dB to one side.
    quiet_db = AUDIBLE_DBFS - 15.0
    notes = 0
    for on, off in _note_spans(etype, src_path, bpm, track.get("engine") or {}):
        stops: list[tuple[float, int, int]] = []  # clip gain, first frame, last frame
        if not clips:
            stops.append((0.0, round(on * S), round(off * S)))
        # A clip plays rendered seconds [trim_start_s, trim_end_s) from its start bar.
        for clip in clips or []:
            trim_s = float(clip.get("trim_start_s", 0.0))
            trim_e = clip.get("trim_end_s")
            lo, hi = max(on, trim_s), off if trim_e is None else min(off, float(trim_e))
            if hi > lo:
                at = float(clip.get("start_bar", 0.0)) * bar_s - trim_s
                stops.append((float(clip.get("gain_db", 0.0)), round((at + lo) * S), round((at + hi) * S)))
        notes += any(
            stop > end_frame and (
                raised
                or _loudest_gain_db(track, bar_s, max(end_frame, start), stop) + clip_gain + master_lift > quiet_db
            )
            for clip_gain, start, stop in stops
        )
    return {tid: {"notes_past_end": notes}} if notes else {}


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
    cut: bool = False,
) -> str:
    if timeline_frames is None:
        timeline_frames = start_frame + render_frames
    src_path = project.resolve_song_asset(song_dir, track["source"])
    payload = {
        "source_sha256": project.file_sha256(src_path),
        "kind": track["kind"],
        "engine": track.get("engine"),
        "clips": track.get("clips"),
        "fx": _marked(track.get("fx") or [], song_dir),
        "bpm": float(bpm),
        "render_frames": int(render_frames),
        "engine_epoch": ENGINE_CACHE_EPOCH,
        "engine_source": _engine_source_hash(),
    }
    engine = track.get("engine") or {}
    current = _current_instrument(song_dir, engine)
    if current:
        payload["instrument_sound"] = project.INSTRUMENT_SOUND
    in_core = current and engine.get("type", "synth") == "synth"
    if in_core or _has_native(track.get("fx")) or _clips_edited(track.get("clips")) or engine.get("type") == "strings":
        payload["core_sha256"] = _core_host().core_sha256()
        if _native_tools().needs_data({"tracks": {"t": track}}):
            native = _native_tools()
            payload["stage_data"] = native.data_hashes(song_dir, native.current_song(song_dir), track["fx"])
    if track["kind"] != "midi":
        # A recording at another rate is converted by these two, as its source48 entry records.
        payload["libraries"] = [np.__version__, scipy.__version__]
    own = project.own_sources(track)
    if own:
        payload["clip_sources"] = {name: project.file_sha256(project.resolve_song_asset(song_dir, name)) for name in own}
    listened = _repair_sources(song_dir, track)
    if listened:
        payload["repair_sources"] = listened
    # Built-in effects and hosted plug-ins come from different code, and a change to
    # either changes what they sound like, so an older stem is stale.
    chain = track.get("fx") or []
    built_in = _built_in_stages(chain)
    if built_in:
        payload["classic_fx"] = classic_fx.source_hash()
    if any(stage["fx"] in classic_fx.FFMPEG_EFFECTS for stage in built_in):
        payload["ffmpeg"] = classic_fx.ffmpeg_version()
    if (track.get("engine") or {}).get("type") in HOSTED_ENGINE_TYPES or _chain_has(chain, "vst", "vst_path"):
        payload["plugin_host"] = plugin_host.source_hash()
    if dependencies:
        payload["dependencies"] = dependencies
    for key in ("timebase", "source_bpm", "warp_mode"):
        if key in track:
            payload[key] = track[key]
    clock = plugin_print.track_clock(song_dir, track)
    if clock:
        payload["plugin_clock"] = dataclasses.asdict(clock)
    # Printed built-in tools hear the bar length, and from EXPORT_SOUND the metre too.
    if bar_s is not None and (track.get("clips") or (track.get("automation") or {}).get("fx") or _has_native(track.get("fx"))):
        payload["bar_s"] = bar_s
    if any(stage.get("sound", 1) >= project.EXPORT_SOUND for stage in payload["fx"] if isinstance(stage, dict) and _has_native([stage])):
        payload["time_signature"] = list(_native_tools().current_song(song_dir).get("time_signature") or (4, 4))
    if loop_end is not None:
        payload["loop_end"] = loop_end
        if cut:
            payload["loop_cut"] = True
    if track["kind"] == "midi" and (track.get("engine") or {}).get("type", "synth") == "synth":
        payload["synth_version"] = 2
    if project.is_tuned_pluck(track):
        # An engine still running older code plays the original loop for this
        # track and writes no marker, so its stem is never reused.
        payload["pluck_loop"] = "allpass"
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


CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024
CACHE_COLD_S = 3600.0
# Written into every cache file. Only a file that carries it is ever deleted.
_CACHE_MARK = "pawmusic render cache"


def _is_cache_entry(path: Path) -> bool:
    try:
        with sf.SoundFile(str(path)) as f:
            return f.comment.startswith(_CACHE_MARK)
    except (OSError, sf.LibsndfileError):
        return False


def _prune_track_cache(
    cache_dir: Path,
    keep: set[str],
    max_bytes: int = CACHE_MAX_BYTES,
    min_age_s: float = CACHE_COLD_S,
    sources: tuple[Path, ...] = (),
    dry_run: bool = False,
) -> list[str]:
    """Bound .paw_cache by deleting only stems no render can still need.

    A stem is removable when the engine marked it as its own, no track uses it
    as a source, this render did not reference it and it has not been touched
    for min_age_s, so a concurrent render's fresh files and every file of the
    current render are always kept. Any other file stays. Nothing is deleted
    while the engine's files fit in max_bytes.
    """
    try:
        entries = []
        for path in cache_dir.glob("*.wav"):
            if path.is_symlink() or not path.is_file():
                continue
            st = path.stat()
            entries.append((path, st.st_size, st.st_mtime, (st.st_dev, st.st_ino)))
    except OSError:
        return []
    if sum(e[1] for e in entries) <= max_bytes:
        return []
    entries = [e for e in entries if _is_cache_entry(e[0])]
    total = sum(e[1] for e in entries)
    keep = {Path(name).name for name in keep}
    now = time.time()
    used: set[tuple[int, int]] = set()
    for source in sources:
        try:
            st = source.stat()
        except OSError:
            continue
        used.add((st.st_dev, st.st_ino))
    removable = [e for e in entries if e[0].name not in keep and now - e[2] >= min_age_s and e[3] not in used]
    removable.sort(key=lambda e: e[2])
    removed: list[str] = []
    for path, size, mtime, _identity in removable:
        if total <= max_bytes:
            break
        try:
            if path.stat().st_mtime != mtime:
                continue  # written again since the scan
            if not dry_run:
                path.unlink()
        except OSError:
            continue
        total -= size
        removed.append(path.name)
    return removed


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
    """Resolve a song's master.fx list to effect stages (empty when unset)."""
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
    return _loudness_report(compare.loudness(audio))


def _loudness_report(measured: dict) -> dict[str, float]:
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


TP_OVERSAMPLE = 4
TP_LOOKAHEAD_MS = 1.5
TP_RELEASE_MS = 100.0
_TP_BLOCK = 1 << 16
_TP_GUARD = 64


def _frame_peak(x: np.ndarray) -> np.ndarray:
    """Stereo-linked absolute peak of each frame."""
    peak = np.abs(x[:, 0])
    for c in range(1, x.shape[1]):
        np.maximum(peak, np.abs(x[:, c]), out=peak)
    return peak


def _render_workers():
    cores = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        cores = min(cores, len(os.sched_getaffinity(0)))
    return max(1, min(8, cores // 2))


def _parallel_blocks(compute, blocks):
    """Keep at most one result per worker in flight, in timeline order."""
    workers = _render_workers()
    blocks = iter(blocks)
    first = list(islice(blocks, workers))
    if workers == 1 or len(first) < 2:
        yield from map(compute, first)
        yield from map(compute, blocks)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(compute, block) for block in first)
        for block in blocks:
            result = pending.popleft().result()
            pending.append(pool.submit(compute, block))
            yield result
        for job in pending:
            yield job.result()


def _true_peak_blocks(audio: np.ndarray, *, misses=False):
    """Yield (start, per-frame stereo-linked 4x oversampled peak) block by block."""
    n = len(audio)

    def block(lo):
        hi = min(n, lo + _TP_BLOCK)
        a, b = max(0, lo - _TP_GUARD), min(n, hi + _TP_GUARD)
        chunk = np.asarray(audio[a:b], dtype=np.float64)
        up = signal.resample_poly(chunk, TP_OVERSAMPLE, 1, axis=0)
        phases = _frame_peak(up).reshape(-1, TP_OVERSAMPLE)[lo - a:hi - a]
        peaks = _frame_peak(chunk[lo - a:hi - a])
        for phase in phases.T:
            np.maximum(peaks, phase, out=peaks)
        if misses:
            return lo, peaks, _tp_check_misses(audio, lo, hi)
        return lo, peaks

    yield from _parallel_blocks(block, range(0, n, _TP_BLOCK))


def true_peak_dbtp(audio: np.ndarray) -> float:
    """Stereo-linked true peak in dBTP: 4x oversampled, never below the sample peak."""
    peak = max((float(p.max()) for _, p in _true_peak_blocks(audio)), default=0.0)
    return 20.0 * math.log10(max(peak, 1e-12))


def _true_peak_gain(x: np.ndarray, peaks: np.ndarray, target: float) -> tuple[np.ndarray, float, int]:
    """One pass of the lookahead/release envelope that keeps every frame's peak under `target`."""
    n = len(x)
    look = max(1, int(round(TP_LOOKAHEAD_MS * 1e-3 * S)))
    tau = TP_RELEASE_MS * 1e-3 * S
    y = np.empty_like(x)
    held = -math.inf
    before = None
    most, reduced = 1.0, 0
    for lo in range(0, n, _TP_BLOCK):
        hi = min(n, lo + _TP_BLOCK)
        need = np.minimum(1.0, target / np.maximum(peaks[lo:min(n, hi + look)], 1e-30))
        ahead = ndimage.minimum_filter1d(need, look + 1, origin=-(look // 2), mode="nearest")[:hi - lo]
        t = np.arange(lo, hi, dtype=np.float64) / tau
        with np.errstate(divide="ignore"):
            run = np.maximum.accumulate(np.maximum(np.log(1.0 - ahead) + t, held))
        held = float(run[-1])
        depth = np.exp(run - t)
        depth[depth < 1e-6] = 0.0
        env = 1.0 - depth
        if before is None:
            before = np.full(look, env[0])
        ext = np.concatenate((before, env))
        before = ext[-look:]
        csum = np.concatenate(([0.0], np.cumsum(ext)))
        avg = (csum[look + 1:] - csum[:-look - 1]) / (look + 1)
        settled = ndimage.minimum_filter1d(ext, look + 1, origin=look // 2, mode="nearest")[look:] >= 1.0
        gain = np.where(settled, 1.0, np.minimum(avg, 1.0))
        block = x[lo:hi]
        y[lo:hi] = np.where(settled[:, None], block, block * gain[:, None])
        most = min(most, float(gain.min()))
        reduced += int(np.count_nonzero(~settled))
    return y, most, reduced


TP_CHECK_OVERSAMPLE = 32
TP_CHECK_HALF = 256
TP_CHECK_LONG_HALF = 2048
TP_CHECK_REACH = 256
_TP_CHECK_MARGIN_DB = 1.0
_TP_CHECK_TOLERANCE_DB = 0.01
_tp_check_cache: dict[Any, np.ndarray] = {}


def _tp_check_taps(half: int) -> np.ndarray:
    if half not in _tp_check_cache:
        up = TP_CHECK_OVERSAMPLE
        _tp_check_cache[half] = signal.firwin(2 * half * up + 1, 1.0 / up, window=("kaiser", 12.0)) * up
    return _tp_check_cache[half]


def _tp_check_losses() -> np.ndarray:
    """How far the 4x meter and the short 32x filter can misread a unit sinusoid, on a grid from 0 to Nyquist in
    cycles per frame: the shortfall of the passband plus the image just above Nyquist that leaks through."""
    if "losses" not in _tp_check_cache:
        grid = np.linspace(0.0, 0.5, 8193)
        four = signal.firwin(20 * TP_OVERSAMPLE + 1, 1.0 / TP_OVERSAMPLE, window=("kaiser", 5.0)) * TP_OVERSAMPLE
        rows = [grid]
        for h, k in ((four, TP_OVERSAMPLE), (_tp_check_taps(TP_CHECK_HALF), TP_CHECK_OVERSAMPLE)):
            gain = np.abs(signal.freqz(h, worN=2.0 * np.pi * np.concatenate((grid, 1.0 - grid)) / k)[1]) / k
            rows.append(np.abs(1.0 - gain[:len(grid)]) + gain[len(grid):])
        _tp_check_cache["losses"] = np.array(rows)
    return _tp_check_cache["losses"]


def _tp_check_misses(x: np.ndarray, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame envelopes of what the 4x meter and the 32x taps leave out of frames lo:hi: the block's
    spectrum weighted by each filter's gain error, taken as an analytic signal. Context inside the file is
    faded so the cut adds no spectrum; past the file's edges there is silence, as the reconstruction sees."""
    n, c = len(x), 2 * TP_CHECK_REACH
    a, b = max(0, lo - c), min(n, hi + c)
    seg = np.zeros((hi - lo + 3 * c, x.shape[1]))
    seg[a - lo + c:b - lo + c] = x[a:b]
    if lo > a:
        seg[a - lo + c:c] *= (0.5 - 0.5 * np.cos(np.pi * (np.arange(lo - a) + 0.5) / (lo - a)))[:, None]
    if b > hi:
        seg[hi - lo + c:b - lo + c] *= (0.5 + 0.5 * np.cos(np.pi * (np.arange(b - hi) + 0.5) / (b - hi)))[:, None]
    m = sp_fft.next_fast_len(len(seg))
    spec = sp_fft.rfft(seg, m, axis=0)
    spec[1:(m + 1) // 2] *= 2.0
    grid, *losses = _tp_check_losses()
    freqs = np.arange(len(spec)) / m
    out = []
    for loss in losses:
        analytic = np.zeros((m, seg.shape[1]), dtype=complex)
        analytic[:len(spec)] = spec * np.interp(freqs, grid, loss)[:, None]
        out.append(_frame_peak(sp_fft.ifft(analytic, axis=0)[c:c + hi - lo]))
    return out[0], out[1]


def _tp_reconstruct(x: np.ndarray, lo: int, hi: int, half: int) -> np.ndarray:
    """Stereo-linked peak of each frame lo:hi in a 32x windowed-sinc reconstruction with silence outside the file."""
    n, up = len(x), TP_CHECK_OVERSAMPLE
    a, b = max(0, lo - half - 1), min(n, hi + half + 1)
    seg = np.zeros((hi - lo + 2 * half + 2, x.shape[1]))
    seg[a - (lo - half - 1):b - (lo - half - 1)] = x[a:b]
    stuffed = np.zeros((len(seg) * up, x.shape[1]))
    stuffed[::up] = seg
    dense = _frame_peak(signal.oaconvolve(stuffed, _tp_check_taps(half)[:, None], axes=0))
    return dense[(2 * half + 1) * up:(2 * half + 1 + hi - lo) * up].reshape(hi - lo, up).max(axis=1)


def _tp_runs(mask: np.ndarray, join: int = 0) -> list[tuple[int, int]]:
    """Start and stop of each run of True, joining runs separated by fewer than `join` frames."""
    edges = np.flatnonzero(mask[1:] != mask[:-1]) + 1
    edges = np.concatenate((([0] if mask[0] else []), edges, ([len(mask)] if mask[-1] else []))).astype(np.int64)
    runs: list[tuple[int, int]] = []
    for start, stop in zip(edges[::2].tolist(), edges[1::2].tolist()):
        if runs and start - runs[-1][1] < join:
            runs[-1] = (runs[-1][0], stop)
        else:
            runs.append((start, stop))
    return runs


def _accurate_true_peaks(audio: np.ndarray, near: float) -> np.ndarray:
    """Per-frame stereo-linked peak of a 32x windowed-sinc reconstruction with silence outside the file.

    Frames whose 4x peak, plus the envelope of what the 4x meter leaves out there, come within
    _TP_CHECK_MARGIN_DB of `near` are reconstructed with the short filter, together with TP_CHECK_REACH
    frames around them; the others keep their 4x reading. Frames that reach `near` once the short filter's
    own shortfall near Nyquist is added, where that shortfall exceeds _TP_CHECK_TOLERANCE_DB, are
    reconstructed again with the long filter, which stays flat to about 23.96 kHz at 48 kHz."""
    x = audio
    n = len(x)
    peaks = np.empty(n, dtype=np.float64)
    hot = np.zeros(n, dtype=bool)
    rest = np.zeros(n, dtype=np.float32)
    gate = near * 10.0 ** (-_TP_CHECK_MARGIN_DB / 20.0)
    _tp_check_losses()
    for lo, p, (four, short) in _true_peak_blocks(x, misses=True):
        hi = lo + len(p)
        peaks[lo:hi] = p
        rest[lo:hi] = short
        hot[lo:hi] = p + four >= gate
    if not hot.any():
        return peaks

    def refine(runs, half):
        _tp_check_taps(half)
        blocks = ((lo, min(stop, lo + _TP_BLOCK)) for start, stop in runs for lo in range(start, stop, _TP_BLOCK))

        def reconstruct(block):
            lo, hi = block
            return lo, hi, _tp_reconstruct(x, lo, hi, half)

        for lo, hi, dense in _parallel_blocks(reconstruct, blocks):
            np.maximum(peaks[lo:hi], dense, out=peaks[lo:hi])

    hot = ndimage.maximum_filter1d(hot.view(np.int8), 2 * TP_CHECK_REACH + 1).view(bool)
    refine(_tp_runs(hot), TP_CHECK_HALF)
    tol = near * (1.0 - 10.0 ** (-_TP_CHECK_TOLERANCE_DB / 20.0))
    unsure = np.zeros(n, dtype=bool)
    for lo in range(0, n, _TP_BLOCK):
        r = rest[lo:lo + _TP_BLOCK]
        unsure[lo:lo + len(r)] = hot[lo:lo + len(r)] & (r > tol) & (peaks[lo:lo + len(r)] + r >= near)
    if unsure.any():
        refine(_tp_runs(unsure, 2 * TP_CHECK_LONG_HALF), TP_CHECK_LONG_HALF)
    return peaks


def _true_peak_safety(audio: np.ndarray, ceiling_db: float) -> tuple[np.ndarray, dict]:
    """Final check of the exported master against a 32x reconstruction; corrects only frames near an over,
    with the same lookahead and release as the true-peak limiter and no makeup gain."""
    x = np.ascontiguousarray(audio, dtype=np.float32)
    limit = 10.0 ** (float(ceiling_db) / 20.0)
    info = {"oversample": TP_CHECK_OVERSAMPLE, "reduced_frames": 0, "max_reduction_db": 0.0, "passes": 0}
    if len(x) == 0:
        return x, info
    peaks = _accurate_true_peaks(x, limit)
    info["input_true_peak_dbtp"] = 20.0 * math.log10(max(float(peaks.max()), 1e-12))
    if float(peaks.max()) <= limit:
        return x, info
    target = limit
    for attempt in range(1, 7):
        y, most, reduced = _true_peak_gain(x, peaks, target)
        tp = float(_accurate_true_peaks(y, limit).max())
        if tp <= limit:
            info.update(max_reduction_db=-20.0 * math.log10(most), reduced_frames=reduced, passes=attempt)
            return y, info
        target *= limit / tp * 10.0 ** (-0.01 / 20.0)
    raise FloatingPointError("True-peak safety did not settle under the ceiling")


def _fixed_gain(audio: np.ndarray, ceiling_db: float) -> tuple[np.ndarray, float]:
    """The whole master turned down by the one amount that puts its highest true peak under the
    ceiling. No frame is treated differently from another; a master already under it is untouched."""
    x = np.ascontiguousarray(audio, dtype=np.float32)
    limit = min(10.0 ** (float(ceiling_db) / 20.0), 1.0 - 2 ** -23)
    peak = float(_accurate_true_peaks(x, limit).max()) if len(x) else 0.0
    if peak <= limit:
        return x, 0.0
    gain = float(np.nextafter(np.float32(limit / peak * 10.0 ** (-0.001 / 20.0)), np.float32(0)))
    return x * np.float32(gain), 20.0 * math.log10(gain)


def _true_peak_limit(audio: np.ndarray, ceiling_db: float) -> tuple[np.ndarray, dict]:
    """Stereo-linked lookahead true-peak limiter with no makeup gain.

    Frames whose neighbourhood stays under the ceiling pass bit-exact. Offline, so the
    lookahead adds no latency: gain falls linearly over the lookahead before an over and
    recovers with an exponential release."""
    x = np.ascontiguousarray(audio, dtype=np.float32)
    n = len(x)
    info = {"mode": "true_peak", "ceiling_dbtp": float(ceiling_db), "max_reduction_db": 0.0, "reduced_frames": 0, "passes": 0}
    limit = 10.0 ** (float(ceiling_db) / 20.0)
    peaks = np.empty(n, dtype=np.float64)
    for lo, p in _true_peak_blocks(x):
        peaks[lo:lo + len(p)] = p
    if n == 0 or float(peaks.max()) <= limit:
        return x, info
    target = limit
    for attempt in range(1, 7):
        y, most, reduced = _true_peak_gain(x, peaks, target)
        tp = max(float(p.max()) for _, p in _true_peak_blocks(y))
        if tp <= limit:
            info.update(max_reduction_db=-20.0 * math.log10(most), reduced_frames=reduced, passes=attempt)
            return y, info
        target *= limit / tp * 10.0 ** (-0.01 / 20.0)
    raise FloatingPointError("True-peak limiter did not settle under the ceiling")


def _protect_master(master, ceiling, extra, true_peak, check_peak, encode_flac, cache):
    """The input is already normalized. Reuse protection only for those exact
    float samples, with the same limits, math libraries and processing code."""
    key = None
    if cache is not None and master.dtype == np.float32:
        key = processed.digest(["master protection", _engine_source_hash(), platform.system(), platform.machine(),
                                scipy.__version__, np.__version__,
                                ceiling, extra, check_peak, encode_flac, hashlib.sha256(np.ascontiguousarray(master)).hexdigest()])
        saved = processed.load(cache, key, len(master), (1,), "protection")
        if saved:
            details, (audio,) = saved
            return (master if details["untouched"] else audio), details
    original = master
    limited = None
    if extra is not None:
        master, limited = _true_peak_limit(master, extra)
    if not np.isfinite(master).all():
        raise FloatingPointError("Non-finite master audio")
    limit = db_to_lin(ceiling) if ceiling is not None else math.inf
    if encode_flac:
        limit = min(limit, 1.0 - 2 ** -23)
    peak = float(np.max(np.abs(master)))
    if true_peak and ceiling is not None and check_peak:
        peak = max(peak, db_to_lin(true_peak_dbtp(master)) * limit / db_to_lin(ceiling))
    attenuation = 1.0
    if peak > limit:
        attenuation = float(np.nextafter(np.float32(limit / peak), np.float32(0)))
        master = master * attenuation
    safety = None
    ceilings = [float(c) for c in (ceiling, extra) if c is not None]
    if true_peak and ceilings:
        master, safety = _true_peak_safety(master, min(ceilings))
    details = {"normalize_limiter": limited, "attenuation": attenuation, "true_peak_check": safety,
               "peak": round(true_peak_dbtp(master), 2), "untouched": master is original}
    if key:
        processed.save(cache, key, details, [master], "protection")
        processed.prune(cache)
    return master, details


MASTER_LIMITERS = ("true_peak", "maximizer", "fixed_gain")


def _master_limiter(master_cfg: dict[str, Any]) -> str:
    """The peak stage a master uses. Songs saved without the key keep the maximizer."""
    mode = master_cfg.get("limiter", "maximizer")
    if mode not in MASTER_LIMITERS:
        raise ValueError(f"master.limiter must be one of {', '.join(MASTER_LIMITERS)}")
    return mode


def _apply_sidechain(
    stems: dict[str, np.ndarray],
    sc_cfg: dict[str, Any] | None,
    gain: np.ndarray | None = None,
) -> None:
    """Duck the targets by the key's follower.

    A range render passes gain, the slice of the follower over the whole song,
    because the follower is normalised by the song's loudest key point.
    """
    if not sc_cfg:
        return
    key_id = sc_cfg.get("key_track")
    if not key_id or key_id not in stems:
        return
    if gain is None:
        gain = _sidechain_gain(stems[key_id], sc_cfg)
        if gain is None:
            return
    norm_env = gain[:, None]
    for tid, amount in (sc_cfg.get("targets") or {}).items():
        if tid in stems:
            stems[tid] = stems[tid] * (1.0 - float(amount) * norm_env)


def _sidechain_gain(key_stem: np.ndarray, sc_cfg: dict[str, Any]) -> np.ndarray | None:
    """The key's follower normalised by its own peak, or None while the key is silent."""
    key = np.max(np.abs(key_stem), axis=1).astype(np.float64)
    if float(np.max(key)) < 1e-8:
        return None
    att_a = math.exp(-1.0 / max(1.0, float(sc_cfg.get("attack_ms", 5.0)) * 0.001 * S))
    rel_a = math.exp(-1.0 / max(1.0, float(sc_cfg.get("release_ms", 120.0)) * 0.001 * S))
    # The follower picks a coefficient per sample, so it cannot be a filter.
    # Iterating Python floats instead of numpy scalars is the same IEEE double
    # arithmetic and stays bit-identical, but several times faster. Blocks keep
    # the Python floats of a whole song from being held at once.
    env = np.empty(len(key), dtype=np.float64)
    cur = 0.0
    for lo in range(0, len(key), 1 << 16):
        block: list[float] = []
        append = block.append
        for x in key[lo : lo + (1 << 16)].tolist():
            a = att_a if x > cur else rel_a
            cur = a * cur + (1.0 - a) * x
            append(cur)
        env[lo : lo + len(block)] = block
    return (env / max(1e-8, float(np.max(env)))).astype(np.float32)


def _wrap_loop_buffer(buf: np.ndarray, start_f: int, end_f: int, fold: bool = False) -> np.ndarray:
    """The loop with its tail added to its start. A tail longer than the loop is dropped past one length,
    or with `fold` keeps coming round."""
    body = scratch.empty(buf[start_f:end_f].shape, buf.dtype)
    body[:] = buf[start_f:end_f]
    tail = buf[end_f:]
    if len(tail) > 0 and len(body) > 0:
        for lo in range(0, len(tail) if fold else 1, len(body)):
            w = min(len(body), len(tail) - lo)
            body[:w] += tail[lo:lo + w]
    return body


def _ebur128(wav_path: Path) -> dict[str, float]:
    measured = _measure_loudness(_load_audio_stereo_48k(wav_path))
    return {key: measured[key] for key in ("lufs", "lra", "true_peak_dbfs")}


def _encode_flac_24(wav_path: Path, flac_path: Path) -> None:
    cp = run_child(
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
    with open(path, "r+b") as f:
        length = f.seek(0, os.SEEK_END)
        pos = 12
        while pos + 8 <= length:
            f.seek(pos)
            header = f.read(8)
            chunk, size = header[:4], int.from_bytes(header[4:], "little")
            if chunk == b"PEAK" and size >= 8 and pos + 16 <= length:
                f.seek(pos + 12)
                if f.read(4) != b"\x00\x00\x00\x00":
                    f.seek(pos + 12)
                    f.write(b"\x00\x00\x00\x00")
                return
            if chunk == b"data":
                return
            pos += 8 + size + (size & 1)


def _write_wav_atomic(path: Path, audio: np.ndarray, *, cache: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp.wav")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        if cache:
            with sf.SoundFile(str(tmp), "w", S, 1 if audio.ndim == 1 else audio.shape[1], "FLOAT") as f:
                f.comment = f"{_CACHE_MARK} {_samples_sha256(audio)}"
                f.write(audio)
        else:
            sf.write(str(tmp), audio, S, subtype="FLOAT")
        _freeze_wav_peak_timestamp(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _samples_sha256(audio: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(audio, dtype=np.float32)).hexdigest()


def _read_cache(path: Path) -> np.ndarray | None:
    """A cached file's samples, (frames, channels), or None when it is not there, cannot be read or no longer
    holds what was written."""
    try:
        with sf.SoundFile(str(path)) as f:
            mark = f.comment
            if f.samplerate != S or f.subtype != "FLOAT":
                return None
            audio = f.read(dtype="float32", always_2d=True)
    except (OSError, sf.LibsndfileError):
        return None
    return audio if mark == f"{_CACHE_MARK} {_samples_sha256(audio)}" else None


def _cached_notes(path: Path) -> list[str] | None:
    """The warnings kept beside a cached stem, or None when that file cannot be read."""
    try:
        notes = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        return None
    return notes if isinstance(notes, list) and all(isinstance(note, str) for note in notes) else None


def _cached_raw_track(
    root: Path,
    cache_dir: Path,
    tid: str,
    track: dict[str, Any],
    bpm: float,
    bar_s: float,
    frames: int,
    start_frame: int,
    timeline_frames: int,
    *,
    use_cache: bool,
    host_mode: str,
    host_timeout: float,
    loop_end: int | None,
    check_audio: bool = True,
    through: int | None = None,
    cut: bool = False,
) -> tuple[np.ndarray | None, str, bool]:
    """Return a track's raw window from .paw_cache, rendering and storing it on a miss."""
    def named():
        deps = _raw_dependencies(track, _instrument_song(root))
        return deps, _track_cache_key(root, track, bpm, frames, start_frame, timeline_frames,
                                      vst_host_mode=host_mode, bar_s=bar_s, loop_end=loop_end, dependencies=deps, cut=cut)

    def written():
        """When the recordings and notes the stem is printed from were last written."""
        names = [track["source"], *project.own_sources(track)]
        if _repair_sources(root, track):
            others = _native_tools().current_song(root)["tracks"]
            names += [others[name]["source"] for name in _repair_sources(root, track) if name in others]
        stats = [project.resolve_song_asset(root, name).stat() for name in names]
        return [(st.st_mtime_ns, st.st_size, st.st_ino) for st in stats]

    deps, key = named()
    _note_source(root, tid, track)
    c_file = cache_dir / f"{tid}_{key[:16]}.wav"
    if use_cache and not deps.get("dynamic_sfz") and c_file.is_file() and not c_file.is_symlink():
        try:
            if not check_audio:
                info = sf.info(str(c_file))
                if (info.samplerate == S and info.frames == frames and info.channels == 2 and info.subtype == "FLOAT"
                        and _cached_notes(c_file.with_suffix(".warnings")) is not None):
                    return None, c_file.name, True
            else:
                raw = _read_cache(c_file)  # a damaged stem is printed again below
                if (raw is not None and raw.shape == (frames, 2) and np.isfinite(raw).all()
                        and _cached_notes(c_file.with_suffix(".warnings")) is not None):
                    return raw, c_file.name, True
        except sf.LibsndfileError:
            pass
    if through is not None and through < frames:
        return _cached_raw_track(
            root, cache_dir, tid, track, bpm, bar_s, through, 0, through, use_cache=use_cache,
            host_mode=host_mode, host_timeout=host_timeout, loop_end=min(through, loop_end or through), check_audio=check_audio,
            # A print that stops before the loop end has nothing to cut.
            cut=cut and through >= (loop_end or through),
        )
    for _attempt in range(3):
        before = written()
        with vst_host.collect_notes() as notes:
            raw = _render_raw_track(
                root, track, bpm, bar_s, frames, start_frame, timeline_frames,
                vst_host_mode=host_mode, vst_host_timeout=host_timeout, loop_end=loop_end,
                use_cache=use_cache, cut=cut,
            )
        if raw.shape != (frames, 2):
            raise ValueError(f"Unexpected frame count or channels for track '{tid}'")
        # A file saved into while it was printed from: kept under the old name, the stem would be
        # played for the old content ever after. Print again from what is there now.
        deps, now = named()
        if now == key and written() == before:
            break
        key, c_file = now, cache_dir / f"{tid}_{now[:16]}.wav"
        _note_source(root, tid, track)
    else:
        raise ValueError(f"The notes or audio of track '{tid}' kept changing while it was printed; render again")
    if running_code.changed():
        # The update may have reached a child process or a late import, so this stem serves this render only.
        c_file = cache_dir / f"{tid}_{uuid.uuid4().hex[:16]}.wav"
    # Kept beside the audio, so that reading it from the cache repeats them. Written first and
    # swapped in whole: a cached stem never has half a note, or one left from an earlier render.
    said = c_file.with_suffix(".warnings")
    if notes:
        said.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(said.parent), prefix=f".{said.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump(notes, out)
            os.replace(tmp_name, said)
        finally:
            Path(tmp_name).unlink(missing_ok=True)
    else:
        said.unlink(missing_ok=True)
    _write_wav_atomic(c_file, raw, cache=True)
    return raw, c_file.name, False


def _range_sidechain_gain(
    root: Path,
    cache_dir: Path,
    tid: str,
    track: dict[str, Any],
    sc_cfg: dict[str, Any],
    bpm: float,
    bar_s: float,
    start_frame: int,
    frames: int,
    timeline_frames: int,
    *,
    use_cache: bool,
    host_mode: str,
    host_timeout: float,
) -> tuple[np.ndarray, set[str]]:
    """The full song's sidechain gain over a range window, and the cache files it used.

    The follower starts at the top of the song and is normalised by the key's
    loudest point, which may lie outside the window. So the key track alone is
    rendered over the whole timeline (the cache entry a full render shares) and
    its follower is cached, so a repeated preview reads only its window.
    """
    deps = _raw_dependencies(track, _instrument_song(root))
    raw_key = _track_cache_key(root, track, bpm, timeline_frames, 0, timeline_frames,
                               vst_host_mode=host_mode, bar_s=bar_s, loop_end=None, dependencies=deps)
    spec = json.dumps({
        "raw": raw_key,
        "gain_db": float(track.get("gain_db", 0.0)),
        "pan": float(track.get("pan", 0.0)),
        "automation": track.get("automation"),
        "bar_s": float(bar_s),
        "attack_ms": float(sc_cfg.get("attack_ms", 5.0)),
        "release_ms": float(sc_cfg.get("release_ms", 120.0)),
    }, sort_keys=True, default=str)
    env_file = cache_dir / f"{tid}_sidechain_{hashlib.sha256(spec.encode('utf-8')).hexdigest()[:16]}.wav"
    if use_cache and not deps.get("dynamic_sfz") and env_file.is_file():
        whole = _read_cache(env_file)  # a damaged entry is computed again below
        gain = np.zeros(0) if whole is None else np.ascontiguousarray(whole[start_frame : start_frame + frames, 0])
        if gain.shape == (frames,) and np.isfinite(gain).all():
            return gain, {env_file.name}
    raw, raw_name, _hit = _cached_raw_track(
        root, cache_dir, tid, track, bpm, bar_s, timeline_frames, 0, timeline_frames,
        use_cache=use_cache, host_mode=host_mode, host_timeout=host_timeout, loop_end=None,
    )
    gain = _sidechain_gain(_track_gain_pan(track, raw, bar_s, 0), sc_cfg)
    if gain is None:
        # A silent key ducks nothing: a factor of exactly one.
        return np.zeros(frames, dtype=np.float32), {raw_name}
    if not running_code.changed():
        _write_wav_atomic(env_file, gain, cache=True)
    return np.ascontiguousarray(gain[start_frame : start_frame + frames]), {raw_name, env_file.name}


def _host_failure_is_partial(track: dict[str, Any], host_mode: str) -> bool:
    """An isolated plug-in failure leaves a partial render instead of stopping it."""
    instrument = (track.get("engine") or {}).get("type") in ("vst3", "paw", "sfz")
    chain = track.get("fx") or []
    hosted_fx = isinstance(chain, str) or any("vst_path" in stage or "vst" in stage for stage in chain)
    return host_mode == "process" and (instrument or hosted_fx)


_TRACK_ERRORS = (RuntimeError, ValueError, OSError, FloatingPointError)


def _track_reason(root: Path, track: dict[str, Any], exc: Exception) -> str:
    """Why a track could not be rendered: files of the song are named from the song, and so is its instrument."""
    text = str(exc) or type(exc).__name__
    for base in {str(root), str(root.resolve()), root.as_posix(), str(root).replace("\\", "\\\\")}:
        text = re.sub(re.escape(base) + r"(?:\\{1,2}|/)", "", text)
    name = re.split(r"[\\/]", str((track.get("engine") or {}).get("path") or ""))[-1]
    if name and name not in text:
        text += f" (instrument file {name})"
    return text


def _track_gain_pan(track: dict[str, Any], raw: np.ndarray, bar_s: float, start_frame: int) -> np.ndarray:
    return _apply_pan_and_gain(
        raw,
        float(track.get("gain_db", 0.0)),
        float(track.get("pan", 0.0)),
        track.get("automation"),
        bar_s,
        start_frame,
    )


def _render_name(name: str) -> str:
    if (not name or name == ".store" or name.endswith((".", " ")) or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            or re.match(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)", name, re.I)):
        raise ValueError(f"Invalid render name: {name!r}")
    return name


_MIX_BLOCK = 1 << 16


def _mix_sum(parts: list[np.ndarray], acc: Any, out: Any) -> np.ndarray:
    """Return np.sum(parts, axis=0, dtype=acc).astype(out), one block of frames at a time.

    Every sample adds the same values in the same order at the same precision, so the
    result is bit-identical while only one block of the stacked parts is held."""
    if len({p.shape for p in parts}) != 1 or parts[0].ndim == 0:
        return np.sum(parts, axis=0, dtype=acc).astype(out)
    mixed = np.empty(parts[0].shape, dtype=out)
    for lo in range(0, len(mixed), _MIX_BLOCK):
        mixed[lo:lo + _MIX_BLOCK] = np.sum([p[lo:lo + _MIX_BLOCK] for p in parts], axis=0, dtype=acc)
    return mixed


def _null_residual(master: np.ndarray, parts: list[np.ndarray]) -> float:
    """Return max |master - float32 sum of parts| without holding the whole sum."""
    if len({p.shape for p in parts} | {master.shape}) != 1 or master.ndim == 0:
        return float(np.max(np.abs(master - np.sum(parts, axis=0, dtype=np.float32))))
    return float(np.max([
        np.max(np.abs(master[lo:lo + _MIX_BLOCK] - np.sum([p[lo:lo + _MIX_BLOCK] for p in parts], axis=0, dtype=np.float32)))
        for lo in range(0, len(master), _MIX_BLOCK)
    ]))


# While a render runs: what each track's notes or audio held when a stem of it was looked up or printed.
_SOURCES_USED: contextvars.ContextVar[dict | None] = contextvars.ContextVar("paw_sources_used", default=None)


def _source_label(tid: str, track: dict) -> str:
    return f"the {'notes' if track.get('kind') == 'midi' else 'audio'} of track {tid}"


def _clip_label(tid: str, name: str) -> str:
    return f"the recording {name} of track {tid}"


def _note_source(root: Path, tid: str, track: dict) -> None:
    used = _SOURCES_USED.get()
    if used is not None:
        for label, name in [(_source_label(tid, track), track["source"]),
                            *((_clip_label(tid, name), name) for name in project.own_sources(track))]:
            used.setdefault(label, set()).add(project.file_sha256(project.resolve_song_asset(root, name)))


def _render_inputs(root: Path, song: dict) -> dict:
    """The files a render of `song` is made from, besides song.json itself: what to call each, and what it
    holds. One that cannot be read now is left out; where the render needs it, it says so itself."""
    found: dict[str, Any] = {}

    def add(label, work):
        try:
            value = work()
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError, AttributeError, StopIteration):
            return
        if value:
            found[label] = json.loads(json.dumps(value))

    tracks = song.get("tracks") or {}
    chains = []
    for tid, track in tracks.items():
        add(_source_label(tid, track), lambda: project.file_sha256(project.resolve_song_asset(root, track["source"])))
        for name in project.own_sources(track):
            add(_clip_label(tid, name), lambda: project.file_sha256(project.resolve_song_asset(root, name)))
        add(f"the instrument or plug-ins of track {tid}", lambda: _raw_dependencies(track))
        add(f"the recordings track {tid} is repaired against", lambda: _repair_sources(root, track))
        chains.append((f"track {tid}", track.get("fx")))
    master = song.get("master") or {}
    for where, chain in [(f"return {name}", bus.get("chain")) for name, bus in (song.get("returns") or {}).items()] + [
            ("the master", master.get("fx"))]:
        if chain:
            add(f"the plug-ins of {where}", lambda: _raw_dependencies({"engine": {}, "fx": chain}))
            chains.append((where, chain))
    for where, chain in chains:
        if _has_native(chain):
            add(f"the files of the tools on {where}", lambda: _native_tools().data_hashes(root, song, chain))
    reference = master.get("reference")
    if isinstance(reference, dict) and reference.get("path"):
        add("the reference recording", lambda: project.file_sha256(_reference_path(root, str(reference["path"]))))
    return found


def _reference_path(root: Path, name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else project.resolve_song_asset(root, name)


def _song_fingerprint(root, song, active, digest=None):
    digest = digest or project.file_sha256
    assets = {
        tid: digest(project.resolve_song_asset(root, song["tracks"][tid]["source"]))
        for tid in active
    }
    for tid in active:
        for name in project.own_sources(song["tracks"][tid]):
            assets[f"{tid}:{name}"] = digest(project.resolve_song_asset(root, name))
        assets.update(_repair_sources(root, song["tracks"][tid], digest))
    chained = [t.get("fx") for t in (song.get("tracks") or {}).values()]
    chained += [r.get("chain") for r in (song.get("returns") or {}).values()]
    chained.append((song.get("master") or {}).get("fx"))
    for chain in chained:
        if _has_native(chain):
            assets.update(_native_tools().data_hashes(root, song, chain))
    return hashlib.sha256(json.dumps([song, assets], sort_keys=True).encode()).hexdigest()


def _as_heard(value):
    """A song with what can be written two ways written one way: a control put back where it was may come
    back as -14 for -14.0, or with a switch that was never named now named off."""
    if isinstance(value, dict):
        return {key: _as_heard(item) for key, item in value.items() if not (key in ("mute", "solo", "bypass") and item is False)}
    if isinstance(value, list):
        return [_as_heard(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _check_unchecked_render(root: Path, song: dict[str, Any], mix: dict[str, Any], tag: str) -> None:
    """A receipt from before the song-end check says nothing about it, so check the unchanged song now."""
    if (song.get("loop") or {}).get("enabled"):
        return
    ts = song.get("time_signature", [4, 4])
    bpm = float(song["bpm"])
    bar_s = midi_ops.beats_per_bar((int(ts[0]), int(ts[1]))) * (60.0 / bpm)
    end_frame = _song_end_frame(song, bar_s)
    played = mix.get("range")
    if played and (played.get("start_frame"), played.get("end_frame")) != (0, end_frame):
        return  # a range render was cut on request
    warnings = _cut_warnings(_content_past_end(
        root, _sounding_tracks(song["tracks"]), bpm, bar_s, end_frame, master=song.get("master"),
        returns=song.get("returns"),
    ))
    if warnings:
        raise ValueError(
            "This render cut off audible material at the song end: " + "; ".join(warnings)
            + ". Raise bars or shorten the clip and render again, or run "
            f"`daw render --tag {tag} --allow-truncation` to accept the cut, then export again."
        )


def _tempo_notes(root: Path, song: dict, tracks: dict) -> list[str]:
    return [
        f"Track '{tid}': {message}"
        for tid, track in _sounding_tracks(tracks).items() if track.get("kind") == "midi"
        for message in [project.midi_tempo_warning(project.resolve_song_asset(root, track["source"]), song)] if message
    ]


def export_warnings(song_dir: Path) -> list[str]:
    """What a project export has to say about the song beyond the path it wrote."""
    root = Path(song_dir).resolve()
    song = project.load_song(root)
    return _tempo_notes(root, song, song["tracks"])


def _export_files(root: Path, tag: str) -> dict[str, Path]:
    # Reusing a tag can leave old files on disk. Only the receipt identifies
    # the stems and returns that actually played in the last completed mix.
    folder = root / "renders" / _render_name(tag)
    receipt = folder / "render_receipt.json"
    if (folder / ".publishing").exists():
        raise ValueError("Render is being published. Retry the export when it finishes.")
    if not receipt.is_file():
        render_song(root, tag=tag, encode_flac=False, measure_loudness=False, final=True)
    storage.restore(root, tag)
    mix = json.loads(receipt.read_text(encoding="utf-8"))
    if mix.get("partial") or mix.get("track_errors"):
        raise ValueError("Cannot export a partial render. Fix the failed tracks and render again.")
    if mix.get("truncation_accepted") is False:
        raise ValueError("This render cut off audible material at the song end. Raise bars or shorten the clip, "
                         "or run `daw render --allow-truncation` to accept the cut, then export again.")
    project.verify_locks(root)
    song = project.load_song(root)
    if (not set(mix["track_stats"]).issubset(song["tracks"])
            or mix.get("song_sha256") != _song_fingerprint(root, song, mix["track_stats"])):
        raise ValueError("Render is stale. Render the current song again before exporting.")
    if mix.get("changed_during_render"):
        raise ValueError(f"Render is stale: {', '.join(mix['changed_during_render'])} changed while it ran. "
                         "Render the current song again before exporting.")
    made_from = mix.get("inputs")
    reference = (song.get("master") or {}).get("reference")
    if made_from is None and isinstance(reference, dict) and reference.get("path"):
        raise ValueError("Render is stale: it does not say which reference recording it used. Render the current "
                         "song again before exporting.")
    if made_from:
        now = _render_inputs(root, song)
        moved = [label for label, value in made_from.items() if label in now and now[label] != value]
        if moved:
            raise ValueError(f"Render is stale: {', '.join(moved)} changed since. Render the current song again "
                             "before exporting.")
    if "truncation_accepted" not in mix:
        _check_unchecked_render(root, song, mix, tag)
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


def _flac_samples(master, chain, start: int, warnings: list[str]):
    """What the 24-bit file holds: the master dithered in the sound core, once.
    The float WAV beside it is left as it is."""
    for stage in chain if isinstance(chain, list) else [chain]:
        if (isinstance(stage, dict) and stage.get("fx") == "paw:dither" and not stage.get("bypass")
                and str((stage.get("params") or {}).get("bits", "16")) != "off"):
            return master
    steps = master.astype(np.float64) * 2 ** 23
    if np.array_equal(steps, np.rint(steps)):
        return master
    try:
        import finishing

        return finishing.finish(master, bits=24, dc=False, start=start)
    except ImportError:
        return master  # a copy of the engine without the sound core
    except RuntimeError as exc:
        warnings.append(f"master.flac was written without dither: {exc}")
        return master


def _file_stamp(path: Path) -> tuple[int, int, int] | None:
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_ino, info.st_size, info.st_mtime_ns


def _published(folder: Path) -> dict[str, Any]:
    """What the receipt in a render folder says each file holds."""
    try:
        files = json.loads((folder / "render_receipt.json").read_text(encoding="utf-8"))["files"]
        return files if isinstance(files, dict) else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _publish_render(folder, stems, returns, master, receipt, flac=None):
    """Finish every fallible encoder first. Install the receipt last, rolling
    back file replacements on failure. Preserve unrelated files such as AI masters.
    A file that already holds these samples, as the receipt beside it says, stays.
    """
    folder.parent.mkdir(parents=True, exist_ok=True)
    with scratch.owned(folder.parent, ".render-") as work, \
            ThreadPoolExecutor(max_workers=max(2, _render_workers())) as hashers:
        stage = work / "new"
        backup = work / "old"
        stage.mkdir()
        before = _published(folder)
        audio = {"master.wav": master}
        audio |= {f"{subdir}/{name}.wav": samples for subdir, group in (("stems", stems), ("returns", returns))
                  for name, samples in group.items()}
        if receipt["master_flac"]:
            audio["master.flac"] = master if flac is None else flac
        kept: dict[str, tuple[dict[str, Any], tuple[int, int, int]]] = {}
        files_of: dict[str, dict[str, Any]] = {}

        def write(rel):
            if rel == "master.flac":
                source = stage / "master.wav"
                if audio[rel] is not master or not source.is_file():
                    source = work / "flac.wav"
                    _write_wav_atomic(source, audio[rel])
                (stage / rel).parent.mkdir(parents=True, exist_ok=True)
                _encode_flac_24(source, stage / rel)
            else:
                _write_wav_atomic(stage / rel, audio[rel])
            # Hashed while the next file is written, so a render waits little for its receipt.
            files_of[rel]["sha256"] = hashers.submit(project.file_sha256, stage / rel)

        def stays(rel) -> bool:
            old, target = before.get(rel), folder / rel
            files_of[rel] = {"samples": _samples_sha256(audio[rel])}
            stamp = _file_stamp(target)
            if (not isinstance(old, dict) or old.get("samples") != files_of[rel]["samples"] or stamp is None
                    or target.is_symlink() or stamp[1] != old.get("bytes") or project.file_sha256(target) != old.get("sha256")):
                return False
            kept[rel] = (old, stamp)
            files_of[rel] = old
            return True

        changed = [rel for rel, same in zip(audio, list(hashers.map(stays, audio))) if not same]
        stems_changed = [rel for rel in changed if rel != "master.flac"]
        # The master first: the FLAC is often made from it.
        if "master.wav" in stems_changed:
            write(stems_changed.pop(stems_changed.index("master.wav")))

        def write_stems():
            for rel in stems_changed:
                write(rel)

        if "master.flac" in changed and _render_workers() > 1:
            with ThreadPoolExecutor(max_workers=1) as pool:
                encoded = pool.submit(write, "master.flac")
                write_stems()
                encoded.result()
        else:
            write_stems()
            if "master.flac" in changed:
                write("master.flac")

        def entry(rel):
            if rel in kept:
                return files_of[rel]
            return {"sha256": files_of[rel]["sha256"].result(), "bytes": (stage / rel).stat().st_size,
                    "samples": files_of[rel]["samples"]}

        receipt["files"] = {rel: entry(rel) for rel in sorted(audio, key=Path)}
        manifest = Path("render_receipt.json")
        (stage / manifest).write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
        folder.mkdir(exist_ok=True)
        installed = []
        from publication import publish
        with publish(folder, recover=True) as transaction:
            try:
                # A file left in place has to be the one that was looked at; if another render
                # or a clean-up has touched it since, it is written after all.
                for rel, (_old, stamp) in list(kept.items()):
                    if _file_stamp(folder / rel) != stamp:
                        wanted = receipt["files"][rel]
                        del kept[rel]
                        files_of[rel] = {"samples": wanted["samples"]}
                        write(rel)
                        receipt["files"][rel] = entry(rel)
                        (stage / manifest).write_text(
                            json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
                        )
                files = [p.relative_to(stage) for p in stage.rglob("*.wav")]
                files.extend([manifest] if "master.flac" in kept else [Path("master.flac"), manifest])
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
                transaction.rolled_back = True
                raise
            storage.released(folder)


def _require_effects(song: dict, tracks_only: bool) -> None:
    """Stop before anything is rendered when the FFmpeg part an older effect needs is missing.
    Only the chains this render runs count."""
    tracks = song.get("tracks") or {}
    heard = _sounding_tracks(tracks)
    sent: set[str] = set()
    for track in heard.values():
        auto = track.get("automation")
        lanes = (auto.get("sends") if isinstance(auto, dict) else None) or {}
        sent |= set(track.get("sends") or {}) | {bus for bus, points in lanes.items() if points}
    keys = _key_sources(song) & set(tracks)
    if keys and (_live_native_tracks(song) or _whole_mix(song)):
        heard |= {tid: tracks[tid] for tid in keys}
    chains = [t.get("fx") for t in heard.values()]
    chains += [r.get("chain") for bus, r in (song.get("returns") or {}).items() if bus in sent]
    if not tracks_only:
        chains.append((song.get("master") or {}).get("fx"))
    for chain in filter(None, chains):
        for stage in _built_in_stages(chain):
            if stage["fx"] in classic_fx.FFMPEG_EFFECTS and not stage.get("bypass"):
                classic_fx.require(stage["fx"])


def _trim_prints(root: Path, song: dict, tid: str, keep: str) -> None:
    cache = root / ".paw_cache"
    entries = []
    try:
        for path in cache.glob("*.wav"):
            if re.fullmatch(re.escape(tid) + r"_[a-f0-9]{16}\.wav", path.name) and not path.is_symlink():
                info = path.stat()
                if info.st_nlink == 1:
                    entries.append((info.st_mtime, path))
        if len(entries) <= 4:
            return
        protected = {keep}
        for file in (root / "renders").glob("*/render_receipt.json"):
            receipt = json.loads(file.read_text(encoding="utf-8"))
            for key in ("raw_files", "raw_returns"):
                protected.update(Path(name).name for name in receipt.get(key, {}).values())
        protected.update(path.name for _, path in sorted(entries, reverse=True)[:4])
        sources = {project.resolve_song_asset(root, name) for t in song["tracks"].values() for name in (t["source"], *project.own_sources(t))}
        reference = ((song.get("master") or {}).get("reference") or {}).get("path")
        if reference:
            sources.add((root / reference).resolve())
        for mtime, path in entries:
            if (path.name not in protected and path not in sources and time.time() - mtime >= CACHE_COLD_S
                    and _is_cache_entry(path) and path.stat().st_mtime == mtime):
                path.unlink()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return


def _print_window(song: dict) -> tuple[float, float, int, int | None, bool]:
    """Tempo, bar length, frames, loop end and whether the loop end cuts, of one track's print."""
    bpm = float(song["bpm"])
    bar_s = midi_ops.beats_per_bar(tuple(song.get("time_signature", [4, 4]))) * (60.0 / bpm)
    loop = song.get("loop") or {}
    if not loop.get("enabled"):
        return bpm, bar_s, _song_end_frame(song, bar_s), None, False
    bars = float(loop["end_bar"] if loop.get("end_bar") is not None else song["bars"])
    tail = float(loop.get("tail_wrap_s", 2))
    if not 0 <= float(loop.get("start_bar", 0)) < bars <= song["bars"] or tail < 0:
        raise ValueError("Invalid loop range or tail")
    return bpm, bar_s, max(1, round((bars * bar_s + tail) * S)), round(bars * bar_s * S), loop.get("past_end") == "cut"


def print_name(song_dir: Path, tid: str) -> str:
    """The name the track's print has in .paw_cache as the song has it now. Nothing is rendered."""
    root = Path(song_dir).resolve()
    song = project.load_song(root)
    native = _native_tools()
    track = native.printed_track(project.get_track(song, _render_name(tid)))
    bpm, bar_s, frames, end, cut = _print_window(song)
    host, _ = vst_host.resolve_mode(None)
    with native.song_data(root, song):
        key = _track_cache_key(root, track, bpm, frames, 0, frames, vst_host_mode=host, bar_s=bar_s,
                               loop_end=end, dependencies=_raw_dependencies(track), cut=cut)
    return f"{tid}_{key[:16]}.wav"


def render_track(
    song_dir: Path, tid: str, *, song: dict | None = None, stop: int | None = None, check_audio: bool = True,
    through: int | None = None,
) -> dict:
    """Print one track for Live, even if muted, stopping before stage `stop` or the live tools."""
    root = Path(song_dir).resolve()
    if song is None:
        song = project.load_song(root)
    track = project.get_track(song, _render_name(tid))
    if track.get("locked") and project.compute_track_lock_sha256(root, track) != track.get("lock_sha256"):
        raise ValueError(f"Locked track integrity check failed: {tid}")
    lost = [clip for clip in track.get("clips") or [] if project.lost_recording(root, clip)]
    if lost:
        kept = [clip for clip in track["clips"] if not project.lost_recording(root, clip)]
        # An empty list would play the track's recording. A clip of no length plays nothing.
        track = dict(track, clips=kept or [{"start_bar": 0.0, "trim_end_s": 0.0}])
    native = _native_tools()
    chain = track.get("fx") or []
    if stop is not None and (type(stop) is not int or not 0 <= stop <= (len(chain) if isinstance(chain, list) else 0)):
        raise ValueError("Invalid stage to stop before")
    if through is not None and (type(through) is not int or through <= 0):
        raise ValueError("Invalid last frame for the print")
    printed = native.printed_track(track, stop)
    bpm, bar_s, frames, end, cut = _print_window(song)
    host, _ = vst_host.resolve_mode(None)
    timeout = vst_host.resolve_timeout(None) if host == "process" else vst_host.DEFAULT_TIMEOUT
    cache = root / ".paw_cache"
    with native.song_data(root, song):
        _, name, hit = _cached_raw_track(
            root, cache, tid, printed, bpm, bar_s, frames, 0, frames, use_cache=True,
            host_mode=host, host_timeout=timeout, loop_end=end, check_audio=check_audio, through=through, cut=cut,
        )
    path = cache / name
    if hit:
        if path.stat().st_nlink == 1:
            os.utime(path)
    else:
        _trim_prints(root, song, tid, name)
    result = {
        "file": name, "cached": hit, "printed": native.live_start(chain) if stop is None else stop,
        "warnings": _cached_notes(path.with_suffix(".warnings")) or [],
    }
    if lost:
        result["missing"] = [{"clip": clip.get("id"), "source": clip["source"]} for clip in lost]
    if through is not None and through < frames and sf.info(path).frames == through:
        result["through"] = through
        result["total"] = frames
    return result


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
    allow_truncation: bool = False,
    tracks_only: bool = False,
    refuse_cut: bool = True,
) -> dict[str, Any]:
    # One reading of the song for the whole render: whatever is saved while it runs belongs to the next one.
    song = project.load_song(Path(song_dir).resolve())
    try:
        import native_tools
    except ModuleNotFoundError as error:
        if error.name != "native_tools":
            raise
        data = contextlib.nullcontext()  # a song that needs the built-in tools stops where it uses them
    else:
        data = native_tools.song_data(song_dir, song)
    root = Path(song_dir).resolve()
    scratch.sweep(root / "renders", ".render-")  # what a stopped export had staged
    # Big arrays lie in files of this render, and no part it uses is dropped while it runs.
    with data, scratch.use(root), processed.session(root):
        return _render_song(
            song_dir, song, tag, use_cache, encode_flac, measure_loudness, start_bar, end_bar, preroll_s,
            master_override, vst_host_mode, vst_host_timeout, final=final, allow_truncation=allow_truncation,
            tracks_only=tracks_only, refuse_cut=refuse_cut,
        )


def _render_song(
    song_dir: Path,
    song: dict[str, Any],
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
    allow_truncation: bool = False,
    tracks_only: bool = False,
    refuse_cut: bool = True,
) -> dict[str, Any]:
    root = Path(song_dir).resolve()
    host_mode, host_source = vst_host.resolve_mode(vst_host_mode)
    host_timeout = vst_host.resolve_timeout(vst_host_timeout) if host_mode == "process" else vst_host.DEFAULT_TIMEOUT
    if master_override is not None:
        # Candidate renders evaluate a master proposal without touching song.json.
        if not isinstance(master_override, dict):
            raise ValueError("master_override must be an object")
        song = dict(song)
        song["master"] = master_override
    project.verify_locks(root)
    _render_name(tag)
    _require_effects(song, tracks_only)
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
    # A loop export that cuts ends where the loop ends and wraps only what rings on. New songs' loops are
    # saved with that choice; a loop saved without one keeps ringing over, as it sounded before.
    current = project.sound_of(song) >= project.EXPORT_SOUND
    past_end = loop_cfg.get("past_end") or "ring"
    if loop_enabled and past_end not in ("cut", "ring"):
        raise ValueError("loop.past_end must be 'cut' or 'ring'")
    loop_cut = loop_enabled and past_end == "cut"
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
        render_s = bars * bar_s + float((song.get("master") or {}).get("tail_pad_s", 2.0))
        timeline_frames = _song_end_frame(song, bar_s)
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
        trim_range = (preroll_frames, window_frames) if range_requested else None
        if range_requested and project.ceiling_in_core(song):
            window_frames += max(0, min(CEILING_AHEAD, timeline_frames - range_end_f))
        out_frames = window_frames

    tracks: dict[str, dict[str, Any]] = song.get("tracks", {})
    any_solo = any(bool(t.get("solo")) for t in tracks.values())

    # A full render ends at the song's bars plus the tail. Report anything
    # that end cuts off, and refuse a final render that would lose audible
    # material unless the caller accepts the cut.
    truncated: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    if not tracks_only and not loop_enabled and range_start_f == 0 and range_end_f == timeline_frames:
        truncated = _content_past_end(
            root, _sounding_tracks(tracks), bpm, bar_s, timeline_frames, use_cache, song.get("master"), song.get("returns"),
        )
        warnings = _cut_warnings(truncated)
        if warnings and final and refuse_cut and not allow_truncation:
            raise ValueError(
                "The song end would cut off audible material: " + "; ".join(warnings)
                + f". The song is {bars} bars plus a {render_s - bars * bar_s:.2f} s tail. Raise bars, "
                "shorten the clip, or render with --allow-truncation to accept the cut."
            )

    cache_dir = root / ".paw_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Before anything is read, so that whatever is saved from here on shows at the end.
    made_from = _render_inputs(root, song)
    sources_used: dict[str, set] = {}
    _SOURCES_USED.set(sources_used)

    rendered_tracks: list[str] = []
    cached_tracks: list[str] = []
    track_errors: dict[str, str] = {}
    raw_files: dict[str, str] = {}
    stems: dict[str, np.ndarray] = {}
    return_inputs: dict[str, np.ndarray] = {}
    return_specs: dict[str, dict[str, Any]] = song.get("returns") or {}

    native_info: dict[str, Any] | None = None
    native_stems: dict[str, str] = {}
    native_audio: dict[str, np.ndarray] = {}
    raw_returns: dict[str, str] = {}
    whole = None
    if _whole_mix(song):
        whole = _render_whole_mix(
            root, cache_dir, song, bpm, bar_s, timeline_frames, l_end_f if loop_enabled else None,
            use_cache=use_cache, host_mode=host_mode, host_timeout=host_timeout, cut=loop_cut,
        )
        window = slice(render_start_frame, render_start_frame + window_frames)
        stems = {tid: np.ascontiguousarray(a[window]) for tid, a in whole["stems"].items()}
        native_info, native_stems, raw_returns = whole["receipt"], whole["raw_files"], whole["raw_returns"]
        rendered_tracks, cached_tracks, track_errors = whole["rendered"], whole["cached"], whole["errors"]
    native_live = [] if whole else _live_native_tracks(song)
    if native_live:
        active_ids = [tid for tid, t in tracks.items() if not t.get("mute") and (not any_solo or t.get("solo"))]
        native_audio, native_info, native_stems = _run_native_tracks(
            root, cache_dir, song, active_ids, bpm, bar_s, timeline_frames,
            use_cache=use_cache, host_mode=host_mode, host_timeout=host_timeout,
            loop_end=l_end_f if loop_cut else None,
        )

    for tid, track in ({} if whole else tracks).items():
        active = (not bool(track.get("mute"))) and (not any_solo or bool(track.get("solo")))
        if not active:
            continue
        loop_end = l_end_f if loop_enabled else None
        try:
            raw, c_name, hit = _cached_raw_track(
                root, cache_dir, tid, _printed_track(track), bpm, bar_s, window_frames, render_start_frame, timeline_frames,
                use_cache=use_cache, host_mode=host_mode, host_timeout=host_timeout, loop_end=loop_end, cut=loop_cut,
            )
            (cached_tracks if hit else rendered_tracks).append(tid)
            raw_files[tid] = c_name
        except Exception as exc:
            if not (isinstance(exc, _TRACK_ERRORS) and _host_failure_is_partial(track, host_mode)):
                exc.failed_tracks = {tid: _track_reason(root, track, exc)}
                raise
            track_errors[tid] = _track_reason(root, track, exc)
            continue

        if tid in native_audio:
            # The core starts at the top of the song; the window is a slice of it.
            raw = np.zeros((window_frames, 2), dtype=np.float32)
            piece = native_audio[tid][render_start_frame : render_start_frame + window_frames]
            raw[: len(piece)] = piece
        processed = _track_gain_pan(track, raw, bar_s, render_start_frame)
        del raw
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
                del send_curve, send_gain
            else:
                send_buf = processed * db_to_lin(float(send_db))
            if bus_name in return_inputs:
                return_inputs[bus_name] += send_buf
            else:
                return_inputs[bus_name] = send_buf
            del send_buf
        del processed

    master_cfg = song.get("master") or {}
    # In the whole mix the core has already applied it.
    sidechain_cfg = None if whole else master_cfg.get("sidechain")
    sc_key_id = sidechain_cfg.get("key_track") if sidechain_cfg else None
    sc_gain = None
    # Live needs every stem the core hears, also of a muted track that keys another.
    raw_files = {**native_stems, **raw_files}
    if loop_enabled and native_live:
        _keep_levels_as(root, song, native_stems, raw_files)
    keep_cache = set(raw_files.values()) | set(raw_returns.values())
    if sc_key_id in native_audio and sc_key_id in stems and (render_start_frame != 0 or window_frames != timeline_frames):
        gain = _sidechain_gain(_track_gain_pan(tracks[sc_key_id], native_audio[sc_key_id], bar_s, 0), sidechain_cfg)
        sc_gain = np.zeros(window_frames, dtype=np.float32)
        if gain is not None:
            piece = gain[render_start_frame : render_start_frame + window_frames]
            sc_gain[: len(piece)] = piece
    elif sc_key_id in stems and (render_start_frame != 0 or window_frames != timeline_frames):
        sc_track = tracks[sc_key_id]
        try:
            sc_gain, sc_files = _range_sidechain_gain(
                root, cache_dir, sc_key_id, sc_track, sidechain_cfg, bpm, bar_s,
                render_start_frame, window_frames, timeline_frames,
                use_cache=use_cache, host_mode=host_mode, host_timeout=host_timeout,
            )
            keep_cache |= sc_files
        except Exception as exc:
            if not (isinstance(exc, _TRACK_ERRORS) and _host_failure_is_partial(sc_track, host_mode)):
                exc.failed_tracks = {sc_key_id: _track_reason(root, sc_track, exc)}
                raise
            track_errors[sc_key_id] = f"sidechain key over the whole song: {_track_reason(root, sc_track, exc)}"
            sidechain_cfg = None

    reference = master_cfg.get("reference")
    inputs = [name for t in tracks.values() for name in (t.get("source", ""), *project.own_sources(t))]
    if isinstance(reference, dict):
        inputs.append(reference.get("path") or "")
    _prune_track_cache(cache_dir, keep_cache, sources=tuple(root / str(path) for path in inputs))

    if final and track_errors:
        setup = sorted({error for error in track_errors.values() if "setup.cmd" in error})
        error = ValueError(" ".join([
            "Cannot publish partial final render. Failed tracks: "
            + "; ".join(f"{tid} ({why})" for tid, why in track_errors.items()),
            *setup,
        ]))
        error.failed_tracks = dict(track_errors)
        raise error
    if sidechain_cfg:
        _apply_sidechain(stems, sidechain_cfg, sc_gain)

    returns_out: dict[str, np.ndarray] = {}
    if whole:
        returns_out = {bus: np.ascontiguousarray(a[render_start_frame : render_start_frame + window_frames]) for bus, a in whole["returns"].items()}
    for bus_name, bus_spec in return_specs.items():
        if bus_name not in return_inputs:
            continue
        with vst_host.collect_notes() as notes:
            wet = _apply_bus_fx(return_inputs.pop(bus_name), bus_spec["chain"], song, bus_spec, render_start_frame,
                                isolated=host_mode == "process")
        warnings += [f"Return '{bus_name}': {message}" for message in notes]
        wet *= db_to_lin(float(bus_spec.get("gain_db", 0.0)))
        returns_out[bus_name] = wet
        del wet

    # Apply loop tail-wrap uniformly to all stems and returns so sums remain exact
    loop_notes: list[str] = []
    if loop_enabled:
        # What still sounds where the tail ends is cut there, and said.
        ends = [*stems.values(), *returns_out.values()] + ([whole["master"]] if whole else [])
        last = [a[max(l_end_f, len(a) - round(0.05 * S)):] for a in ends]
        if any(a.size and float(np.max(np.abs(a))) > 10.0 ** (AUDIBLE_DBFS / 20.0) for a in last):
            loop_notes.append(f"Something still sounds when the loop tail ends after {tail_wrap_s:g} s and is cut "
                              "there. Raise the loop tail to keep it.")
        for tid in list(stems):
            stems[tid] = _wrap_loop_buffer(stems[tid], l_start_f, l_end_f, fold=current)
        for bus_name in list(returns_out):
            returns_out[bus_name] = _wrap_loop_buffer(returns_out[bus_name], l_start_f, l_end_f, fold=current)

    def _trim(buf: np.ndarray) -> np.ndarray:
        if trim_range is None:
            return buf
        lo, hi = trim_range
        return np.ascontiguousarray(buf[lo:hi])

    if tracks_only:
        return {"stems": {tid: _trim(a) for tid, a in stems.items()}, "returns": {bus: _trim(a) for bus, a in returns_out.items()},
                "partial": bool(track_errors), "track_errors": track_errors}

    master_fx_spec = master_cfg.get("fx") or []
    master_gain_db = float(master_cfg.get("gain_db", 0.0))
    if whole:
        master = np.ascontiguousarray(whole["master"][render_start_frame : render_start_frame + window_frames])
        if loop_enabled:
            master = _wrap_loop_buffer(master, l_start_f, l_end_f, fold=current)
    else:
        dry_and_wet = list(stems.values()) + list(returns_out.values())
        if dry_and_wet:
            master = _mix_sum(dry_and_wet, np.float64, np.float32)
        else:
            master = np.zeros((out_frames, 2), dtype=np.float32)
        if master_fx_spec:
            # A loop's stems start at its first bar.
            with vst_host.collect_notes() as notes:
                master = _apply_bus_fx(master, master_fx_spec, song, master_cfg,
                                       l_start_f if loop_enabled else render_start_frame, isolated=host_mode == "process")
            warnings += [f"Master: {message}" for message in notes]
        if master_gain_db != 0.0:
            master = master * db_to_lin(master_gain_db)

    ceiling_db = master_cfg.get("ceiling_db")
    limiter_mode = _master_limiter(master_cfg)
    if limiter_mode == "true_peak" and ceiling_db is not None and not math.isfinite(float(ceiling_db)):
        raise ValueError("master.ceiling_db must be a finite number or null")
    limiter_info: dict[str, Any] | None = None
    ends = ceiling_stage(song, bool(whole))["stage"]
    if ends == "core_limiter" and whole:
        limiter_info = {"mode": "true_peak", "ceiling_dbtp": float(ceiling_db), "in": "core"}
    elif ends == "core_limiter":
        limited = _ceiling_in_core(master, song)
        limiter_info = {"mode": "true_peak", "ceiling_dbtp": float(ceiling_db), "in": "core"} | _ceiling_held(master, limited)
        master = limited
    elif ends == "true_peak":
        if project.ceiling_in_core(song):
            warnings.append("This copy of the engine has no sound core, so the ceiling is the older limiter.")
        master, limiter_info = _true_peak_limit(master, float(ceiling_db))
    elif ends == "fixed_gain":
        # The one gain is worked out below, once the loudness target has had its say.
        limiter_info = {"mode": "fixed_gain", "ceiling_dbtp": float(ceiling_db), "gain_db": 0.0}
    elif ends != "none":
        lim = classic_fx.Limiter(threshold_db=float(ceiling_db), release_ms=80.0)
        master = np.ascontiguousarray(_process_stage(lim, master.T.copy(), reset=True).T, dtype=np.float32)
        limiter_info = {"mode": "maximizer", "ceiling_dbfs": float(ceiling_db)}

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
        ref_path = _reference_path(root, str(reference_cfg["path"]))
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
    measured_audio = reading = None

    def measure(audio):
        nonlocal measured_audio, reading
        if audio is not measured_audio:
            reading = compare.loudness(audio)
            measured_audio = audio
        return reading

    if normalized:
        pre = measure(master)
        cur_lufs = float(pre["lufs"])
        # EBU R128's absolute gate and sub-400 ms readings are not a gain target.
        if len(master) < round(0.4 * S) or not math.isfinite(cur_lufs) or cur_lufs <= -70.0:
            normalize_gain_db = 0.0
        else:
            normalize_gain_db = float(target_lufs) - cur_lufs
            if normalize_gain_db:
                master = master * db_to_lin(normalize_gain_db)
    tp_cfg = master_cfg.get("true_peak_ceiling_dbtp", -1.0)
    tp_ceiling = None
    if normalized and tp_cfg is not None:
        if isinstance(tp_cfg, bool) or not isinstance(tp_cfg, (int, float)) or not math.isfinite(float(tp_cfg)):
            raise ValueError("master.true_peak_ceiling_dbtp must be a finite number or null")
        tp_ceiling = float(tp_cfg)
        if limiter_mode == "maximizer" and float(measure(master)["true_peak"]) > tp_ceiling:
            lim = classic_fx.Limiter(threshold_db=tp_ceiling, release_ms=80.0)
            master = np.ascontiguousarray(
                _process_stage(lim, np.ascontiguousarray(master.T, dtype=np.float32), reset=True).T, dtype=np.float32
            )
            tp_check = float(measure(master)["true_peak"])
            if tp_check > tp_ceiling:
                master = master * db_to_lin(tp_ceiling - tp_check)

    true_peak = limiter_mode in ("true_peak", "fixed_gain")
    if limiter_mode == "fixed_gain":
        ceilings = [float(c) for c in (ceiling_db, tp_ceiling) if c is not None]
        if ceilings:
            master, gain_db = _fixed_gain(master, min(ceilings))
            if limiter_info is not None:
                limiter_info["gain_db"] = gain_db
        tp_ceiling = None
    reuse = use_cache and true_peak and (ceiling_db is not None or tp_ceiling is not None)
    master, protection = _protect_master(master, ceiling_db, tp_ceiling if true_peak else None, true_peak,
                                          reference_applied or normalized, encode_flac, root if reuse else None)
    attenuation = protection["attenuation"]
    safety_info = protection["true_peak_check"]
    master_info = {
        "peak_gain_db": float(compare.db(attenuation)),
        "gain_db": master_gain_db,
        "fx": master_fx_spec if isinstance(master_fx_spec, list) else [master_fx_spec],
        "normalized": normalized,
        "target": target_lufs,
        "normalize": normalize_flag,
        "normalize_gain_db": normalize_gain_db,
        "true_peak_ceiling_dbtp": master_cfg.get("true_peak_ceiling_dbtp"),
        "limiter": limiter_info,
        "normalize_limiter": protection["normalize_limiter"],
        "true_peak_check": safety_info,
    }

    out_dir = root / "renders" / tag
    master_wav = out_dir / "master.wav"
    master_flac = out_dir / "master.flac"

    # Null check when linear sum (no master chain, ceiling limiter, gain, normalise or reference)
    null_residual = None
    dry_and_wet = list(stems.values()) + list(returns_out.values())
    untouched = ceiling_db is None or (
        limiter_info is not None and limiter_info.get("reduced_frames") == 0
        and (safety_info is None or safety_info["reduced_frames"] == 0)
    )
    if (
        untouched
        and attenuation == 1.0
        and master_gain_db == 0.0
        and not master_fx_spec
        and not normalized
        and not reference_applied
        and dry_and_wet
    ):
        null_residual = _null_residual(master, dry_and_wet)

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

    loudness_info = None
    if measure_loudness:
        loudness_info = _loudness_report(reading) if master is measured_audio else _measure_loudness(master)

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

    song_sha256 = _song_fingerprint(root, song, stems)
    now = _render_inputs(root, song)
    changed = [label for label in dict.fromkeys([*made_from, *now])
               if now.get(label) != made_from.get(label)
               or (label in sources_used and sources_used[label] != {made_from.get(label)})]
    changed_note = [f"Changed while the render ran: {', '.join(changed)}. Render again."] if changed else []
    tempo_notes = _tempo_notes(root, song, tracks)
    receipt = {
        "song_name": song["name"],
        "song_sha256": song_sha256,
        "heard_sha256": _song_fingerprint(root, _as_heard(song), stems),
        "inputs": made_from,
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
        "master_true_peak_dbtp": protection["peak"],
        "master_rms_dbfs": rms_dbfs(master),
        "master": master_info,
        "reference": reference_info,
        "loudness": loudness_info,
        "null_residual_max_abs": null_residual,
        "truncated": truncated,
        "truncation_accepted": allow_truncation or not warnings,
        "warnings": warnings + loop_notes + changed_note + tempo_notes + (whole["warnings"] if whole else []) + [
            f"Track '{tid}': {message}"
            for tid, name in raw_files.items()
            for message in _cached_notes((cache_dir / name).with_suffix(".warnings")) or []
        ] + (["PawMusic was updated while this render ran. Render again."] if running_code.changed() else []),
        "end_pad_256_max_abs": end_256_peak,
        "loop_seam": seam_info,
        "master_wav": str(master_wav),
        "master_flac": str(master_flac) if encode_flac else None,
    }
    if changed:
        receipt["changed_during_render"] = changed
    if raw_returns:
        receipt["raw_returns"] = raw_returns
    if native_info is not None:
        receipt["native"] = native_info
    if host_mode == "process":
        receipt["vst_host"] = {"mode": host_mode, "source": host_source, "timeout_s": host_timeout}
        receipt["track_errors"] = track_errors
    flac = None
    if encode_flac:
        start = render_start_frame + (trim_range[0] if trim_range is not None else 0)
        flac = _flac_samples(master, master_fx_spec, start, warnings)
    try:
        options = {key: value for key, value in
                   (("start_bar", start_bar_v), ("end_bar", end_bar_v), ("preroll_s", preroll_v)) if value}
        receipt["recipe"] = storage.capture(root, song, options)
    except (OSError, RuntimeError, ValueError) as exc:
        receipt["recipe"] = {"why": f"the song state could not be kept: {exc}"}
    _publish_render(out_dir, stems, returns_out, master, receipt, **({} if flac is None else {"flac": flac}))
    storage.seen(root, tag)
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
    "limiter",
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
        elif key == "limiter":
            if value not in MASTER_LIMITERS:
                raise ValueError(f"{where}: limiter must be one of {', '.join(MASTER_LIMITERS)}")
            out[key] = value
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
        master = directory / "master.wav"
        if ((directory / ".publishing").exists()
                or project.file_sha256(directory / "render_receipt.json") != candidate.get("receipt_sha256")
                or (project.file_sha256(master) if master.is_file()
                    else (storage.entry(directory, "master.wav") or {}).get("sha256")) != candidate.get("master_sha256")):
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
            refuse_cut=False,  # ranking measures what plays; export of a cut render still refuses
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
                "warnings": receipt["warnings"],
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
    storage.hold(root, tag, "an exported LMMS project reads its files")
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
        "--allow-truncation",
        action="store_true",
        help="Publish a final render even when the song end cuts off audible audio or notes",
    )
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
            allow_truncation=args.allow_truncation,
        )
        print(json.dumps(receipt, indent=2))
    elif args.cmd in ("export-dawproject", "export-mmp"):
        write = export_dawproject if args.cmd == "export-dawproject" else export_mmp
        print(write(args.song_dir, args.output, tag=args.tag))
        for message in export_warnings(args.song_dir):
            print(message, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
