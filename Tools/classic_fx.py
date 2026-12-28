"""PawMusic's own versions of the built-in effects that older songs name, such as {"fx": "Reverb"}.

The names, parameters, value checks and call form stay as they were, so those songs load and keep
their sound. The sound itself is Tools/classic/classic_fx.cpp, built here from source on first use;
MP3 compression and pitch shifting are done by the installed FFmpeg, run as a separate program.
New songs use the `paw:` tools of the sound core. For a pitch shift of up to two octaves down, the
library reads the signal slower first and FFmpeg only stretches it back.

    reverb = classic_fx.Reverb(room_size=0.4, wet_level=0.3)
    wet = reverb(stereo, 48000)                 # (2, frames) float32, same shape as given
    wet = reverb(block, 48000, reset=False)     # carries on from the block before
"""

from __future__ import annotations

import bisect
import ctypes
import functools
import hashlib
import math
import numbers
import os
import shutil
import subprocess as sp
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

import child_process
import plugin_host
import resample_gaps
import running_code
from layout import D

SOURCE = Path(__file__).resolve().parent / "classic" / "classic_fx.cpp"
_WINDOWS = os.name == "nt"
_build_lock = threading.Lock()


def _hash_sources() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(resample_gaps.__file__), SOURCE):
        digest.update(path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


_SOURCE_HASH = _hash_sources()


def source_hash() -> str:
    """Identifies the code that renders these effects: part of the render-cache key. Taken when loaded."""
    return _SOURCE_HASH


def library_path() -> Path:
    """The built effects, compiling them first when the sources are new."""
    folder = D / "classic_fx" / source_hash()
    target = folder / ("classic_fx.dll" if _WINDOWS else "classic_fx.so")
    with _build_lock:
        if target.is_file():
            return target
        if _hash_sources() != _SOURCE_HASH:
            raise RuntimeError(running_code.UPDATED)
        folder.mkdir(parents=True, exist_ok=True)
        partial = folder / f"partial-{os.getpid()}-{target.name}"
        position = [] if _WINDOWS else ["-fPIC"]
        command = [*plugin_host._compiler(), "-std=c++17", "-O2", "-ffp-contract=off", "-shared", *position,
                   str(SOURCE), "-o", str(partial)]
        cache = str(D / "classic_fx" / "zig-cache")
        try:
            built = sp.run(command, capture_output=True, text=True, errors="replace", timeout=900,
                           env={**os.environ, "ZIG_LOCAL_CACHE_DIR": cache, "ZIG_GLOBAL_CACHE_DIR": cache},
                           creationflags=sp.CREATE_NO_WINDOW if _WINDOWS else 0)
            if built.returncode:
                raise RuntimeError(f"Building PawMusic's built-in effects failed: {built.stderr[-2000:]}")
            plugin_host.install_built(partial, target)
        finally:
            partial.unlink(missing_ok=True)
        for old in folder.parent.iterdir():
            if old != folder:
                shutil.rmtree(old, ignore_errors=True)
    return target


@functools.cache
def _library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(library_path()))
    lib.pawfx_new.restype = ctypes.c_void_p
    lib.pawfx_new.argtypes = [ctypes.c_int, ctypes.c_double]
    lib.pawfx_free.argtypes = [ctypes.c_void_p]
    lib.pawfx_read.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_double]
    lib.pawfx_process.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_int]
    return lib


def _finite(check=None):
    def both(value: float) -> None:
        if not math.isfinite(value):
            raise ValueError("The value must be a finite number.")
        if check:
            check(value)
    return both


def _range(low: float, high: float, message: str):
    def check(value: float) -> None:
        if not low <= value <= high:
            raise ValueError(message)
    return check


def _positive(message: str):
    def check(value: float) -> None:
        if value <= 0:
            raise ValueError(message)
    return check


def _not_negative(message: str):
    def check(value: float) -> None:
        if value < 0:
            raise ValueError(message)
    return check


class Effect:
    """One stage. Parameters are attributes and may be changed between blocks."""

    KIND = -1
    PARAMS: tuple[tuple[str, Any, Any], ...] = ()
    AUTOMATED = True  # False for an effect that takes a whole signal at a time
    HELD: tuple[str, ...] = ()  # settings that keep one value through a render

    @classmethod
    def automatable(cls, name: str) -> bool:
        """Whether an automation lane can move this setting."""
        return cls.AUTOMATED and name not in cls.HELD and any(
            known == name and not isinstance(default, (str, bool)) for known, default, _check in cls.PARAMS)

    @classmethod
    def check_lane(cls, name: str, values: list[float]) -> None:
        """Raises for an automation lane that could not be rendered."""
        if not cls.AUTOMATED:
            raise ValueError(f"{cls.__name__} does not support parameter automation.")
        if name not in {known for known, _default, _check in cls.PARAMS}:
            raise ValueError(f"{cls.__name__} has no setting '{name}'.")
        probe = cls()
        for value in values:
            setattr(probe, name, value)
        if name in cls.HELD and len({float(np.float32(value)) for value in values}) > 1:
            raise ValueError(f"{cls.__name__} {name} cannot change during a song.")

    def __init__(self, *args: Any, **params: Any):
        names = [name for name, _default, _check in self.PARAMS]
        if len(args) > len(names) or set(params) - set(names[len(args):]):
            raise TypeError(f"{type(self).__name__} takes these parameters: {', '.join(names) or 'none'}")
        object.__setattr__(self, "_handle", None)
        for name, default, _check in self.PARAMS:
            setattr(self, name, default)
        for name, value in [*zip(names, args), *params.items()]:
            setattr(self, name, value)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in {known for known, _default, _check in self.PARAMS}:
            raise AttributeError(f"{type(self).__name__} has no parameter '{name}'")
        for known, default, check in self.PARAMS:
            if known != name:
                continue
            if isinstance(default, str):
                if value != default:
                    raise TypeError(f"{type(self).__name__} {name} cannot be changed from a song.")
            else:
                if value is None and isinstance(default, bool):
                    value = False
                if not isinstance(value, (numbers.Real, np.bool_)):
                    raise TypeError(f"{type(self).__name__} {name} must be a number.")
                if not isinstance(default, bool):
                    value = float(np.float32(value))
                if check:
                    check(float(value))
        object.__setattr__(self, name, value)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} " + " ".join(f"{n}={getattr(self, n)!r}" for n, _d, _c in self.PARAMS) + ">"

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            _library().pawfx_free(handle[0])

    def _values(self) -> list[float]:
        return [float(getattr(self, name)) for name, default, _check in self.PARAMS if not isinstance(default, str)]

    def _continues(self, reset: bool) -> None:
        """Refuses a change between blocks that the stream cannot take."""

    def __call__(self, input_array: Any, sample_rate: float, buffer_size: int = 8192, reset: bool = True) -> np.ndarray:
        audio = np.asarray(input_array, dtype=np.float32)
        if audio.ndim not in (1, 2):
            raise ValueError("Audio must be one channel or a two-dimensional array.")
        flipped = audio.ndim == 2 and audio.shape[0] > audio.shape[1]
        planar = np.ascontiguousarray(audio.T if flipped else audio)
        channels = 1 if planar.ndim == 1 else planar.shape[0]
        frames = planar.shape[-1]
        if channels not in (1, 2):
            raise ValueError("Built-in effects work on mono or stereo audio.")
        out = np.zeros_like(planar)
        self._continues(reset)
        if frames:
            self._process(planar, out, channels, frames, float(sample_rate), reset)
        return np.ascontiguousarray(out.T) if flipped else out

    process = __call__

    def _process(self, audio: np.ndarray, out: np.ndarray, channels: int, frames: int, rate: float, reset: bool) -> None:
        lib = _library()
        setup = (rate, channels)
        handle = self._handle
        if handle is None or handle[1] != setup:
            if handle:
                lib.pawfx_free(handle[0])
            handle = (lib.pawfx_new(self.KIND, rate), setup)
            object.__setattr__(self, "_handle", handle)
            reset = True
        values = self._values()
        params = (ctypes.c_double * 8)(*values)
        lib.pawfx_process(handle[0], params, audio.ctypes.data, out.ctypes.data, channels, frames, int(reset))

    def reset(self) -> None:
        handle = self._handle
        if handle:
            _library().pawfx_free(handle[0])
            object.__setattr__(self, "_handle", None)


class Gain(Effect):
    KIND = 0
    PARAMS = (("gain_db", 1.0, None),)


class Clipping(Effect):
    KIND = 1
    PARAMS = (("threshold_db", -6.0, None),)


class Distortion(Effect):
    KIND = 2
    PARAMS = (("drive_db", 25.0, None),)


class Invert(Effect):
    KIND = 3


class Bitcrush(Effect):
    KIND = 4
    PARAMS = (("bit_depth", 8.0, _range(0.0, 32.0, "Bit depth must be between 0 and 32 bits.")),)


class HighpassFilter(Effect):
    KIND = 5
    PARAMS = (("cutoff_frequency_hz", 50.0, None),)


class LowpassFilter(Effect):
    KIND = 6
    PARAMS = (("cutoff_frequency_hz", 50.0, None),)


_SHELF = (("cutoff_frequency_hz", 440.0, _positive("Cutoff frequency must be above 0 Hz.")),
          ("gain_db", 0.0, None),
          ("q", float(np.float32(math.sqrt(0.5))), _positive("Q must be above 0.")))


class PeakFilter(Effect):
    KIND = 7
    PARAMS = _SHELF


class LowShelfFilter(Effect):
    KIND = 8
    PARAMS = _SHELF


class HighShelfFilter(Effect):
    KIND = 9
    PARAMS = _SHELF


class Compressor(Effect):
    KIND = 10
    PARAMS = (("threshold_db", 0.0, None),
              ("ratio", 1.0, _range(1.0, math.inf, "Compressor ratio must be a value >= 1.0.")),
              ("attack_ms", 1.0, None), ("release_ms", 100.0, None))


class Limiter(Effect):
    KIND = 11
    PARAMS = (("threshold_db", -10.0, None), ("release_ms", 100.0, None))


class NoiseGate(Effect):
    KIND = 12
    PARAMS = (("threshold_db", -100.0, None), ("ratio", 10.0, None), ("attack_ms", 1.0, None), ("release_ms", 100.0, None))


class Delay(Effect):
    KIND = 13
    PARAMS = (("delay_seconds", 0.5, _range(0.0, 30.0, "Delay (in seconds) must be between 0.0s and 30s.")),
              ("feedback", 0.0, _range(0.0, 1.0, "Feedback must be between 0.0 and 1.0.")),
              ("mix", 0.5, _range(0.0, 1.0, "Mix must be between 0.0 and 1.0.")))


class Chorus(Effect):
    KIND = 14
    PARAMS = (("rate_hz", 1.0, _range(0.0, 100.0, "Rate must be between 0 Hz and 100 Hz.")),
              ("depth", 0.25, None), ("centre_delay_ms", 7.0, None), ("feedback", 0.0, None),
              ("mix", 0.5, _range(0.0, 1.0, "Mix must be between 0.0 and 1.0.")))


class Phaser(Effect):
    KIND = 15
    PARAMS = (("rate_hz", 1.0, _finite()),  # negative and very fast sweeps have always been taken
              ("depth", 0.5, None), ("centre_frequency_hz", 1300.0, None), ("feedback", 0.0, None), ("mix", 0.5, None))


def _unit(name: str):
    return _range(0.0, 1.0, f"{name} value must be between 0.0 and 1.0.")


class Reverb(Effect):
    KIND = 16
    PARAMS = (("room_size", 0.5, _unit("Room Size")), ("damping", 0.5, _unit("Damping")),
              ("wet_level", 0.33, _unit("Wet Level")), ("dry_level", 0.4, _unit("Dry Level")),
              ("width", 1.0, _unit("Width")), ("freeze_mode", 0.0, _unit("Freeze Mode")))


class LadderFilter(Effect):
    """The 12 dB low-pass. A song cannot name another mode."""

    KIND = 17
    PARAMS = (("mode", "LPF12", None), ("cutoff_hz", 200.0, None),
              ("resonance", 0.0, _range(0.0, 1.0, "Resonance must be between 0.0 and 1.0.")),
              ("drive", 1.0, _range(1.0, math.inf, "Drive must be greater than 1.0.")))

    def _values(self) -> list[float]:
        return [0.0, *super()._values()]


class BrickwallLimiter(Effect):
    KIND = 18
    HELD = ("lookahead_ms",)
    PARAMS = (("ceiling_db", -1.0, _finite()),
              ("release_ms", 100.0, _finite(_positive("release_ms must be above 0."))),
              ("lookahead_ms", 5.0, _finite(_range(math.ulp(0.0), 100.0, "lookahead_ms must be in (0, 100]"))),
              ("true_peak", False, None))

    def _continues(self, reset: bool) -> None:
        if not reset and self.lookahead_ms != getattr(self, "_lookahead", self.lookahead_ms):
            raise ValueError("BrickwallLimiter buffers audio and cannot support block automation")
        object.__setattr__(self, "_lookahead", self.lookahead_ms)


@functools.cache
def _measured_gaps() -> tuple[list[float], list[int]]:
    entries = [entry.split(":") for entry in resample_gaps.TABLE.split()]
    return [float(np.float32(rate)) for rate, _ in entries], [int(silence) for _, silence in entries]


def _resample_gap(target: float) -> int:
    """The silence the old effect put after the first block of an automated Resample, for a target rate at
    48 kHz. Outside the measured 4000 to 192000 Hz it is the nearest rule the old effect mostly followed."""
    rates, gaps = _measured_gaps()
    if rates[0] <= target <= 192000:
        return gaps[bisect.bisect_right(rates, target) - 1]
    if target >= 375 and 48000 % target == 0:
        ratio = int(48000 // target)
        return 64 + 64 * ratio + 64 % ratio
    if target % 48000 == 0:
        return 64 + int(64 * 48000 // target)
    ratio = 48000 / target
    return math.floor(64 * (ratio + 1) + 0.5) + 64 - math.floor(math.floor(64 / ratio) * ratio)


class Resample(Effect):
    """Down to a lower rate and back. A song cannot name another quality."""

    KIND = 19
    PARAMS = (("target_sample_rate", 8000.0,
               _finite(_range(1.0, 1e7, "Target sample rate must be between 1 Hz and 10 MHz."))),
              ("quality", "WindowedSinc32", None))

    def _values(self) -> list[float]:
        return [self.target_sample_rate, float(_resample_gap(self.target_sample_rate))]


class GSMFullRateCompressor(Effect):
    """The sound of a GSM phone call (GSM 06.10 full rate at 8 kHz). A song cannot name another quality."""

    KIND = 20
    PARAMS = (("quality", "WindowedSinc8", None),)
    AUTOMATED = False

    def _continues(self, reset: bool) -> None:
        if not reset:
            raise ValueError("GSMFullRateCompressor buffers audio and cannot support block automation")


# Where the old effect put its MP3 frames (this much silence ahead of the signal) and the codec's own delay.
_MP3_LEAD, _MP3_DELAY = 200, 1105
_MP3_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)


_FFMPEG_INSTALL = ('on Windows: winget install "FFmpeg (Essentials Build)"' if _WINDOWS
                   else "on Linux: your distribution's ffmpeg package")


class MissingFfmpeg(RuntimeError):
    """The installed FFmpeg, or the part of it an older effect needs, is not there."""


@functools.cache
def _ffmpeg_listing(program: str, what: str) -> str:
    listed = child_process.run_child([program, "-hide_banner", what], capture_output=True, timeout=60)
    return listed.stdout.decode("utf-8", "replace")


def ffmpeg_version() -> str:
    """The installed FFmpeg's first line: part of the render-cache key of the effects it makes."""
    program = shutil.which("ffmpeg")
    return _ffmpeg_listing(program, "-version").split("\n")[0].strip() if program else "none"


class _Ffmpeg(Effect):
    """An effect the installed FFmpeg makes, from a whole signal at a time."""

    NEEDS = ("", "", "")  # how FFmpeg lists the part, its name, what it is
    AUTOMATED = False

    def _continues(self, reset: bool) -> None:
        if not reset:
            raise ValueError(f"{type(self).__name__} buffers audio and cannot support block automation")

    def _program(self) -> str:
        listing, part, what = self.NEEDS
        program = shutil.which("ffmpeg")
        if program and f" {part} " in _ffmpeg_listing(program, listing):
            return program
        found = f"the FFmpeg at {program} does not have it" if program else "no FFmpeg is on PATH"
        raise MissingFfmpeg(f"{type(self).__name__} needs FFmpeg with the '{part}' {what}, and {found}. "
                            f"Install FFmpeg with it ({_FFMPEG_INSTALL}) and put it on PATH. Nothing already rendered was changed.")

    def _run(self, arguments: list[str], data: bytes) -> bytes:
        done = child_process.run_child([self._program(), "-hide_banner", "-nostdin", "-loglevel", "error", *arguments],
                                       input=data, capture_output=True, timeout=1800)
        if done.returncode:
            raise RuntimeError(f"{type(self).__name__}: FFmpeg failed: {done.stderr.decode('utf-8', 'replace')[-500:]}")
        return done.stdout

    def _process(self, audio, out, channels, frames, rate, reset) -> None:
        heard = self._render(audio.reshape(channels, frames), channels, int(rate))[:, :frames]
        result = np.zeros((channels, frames), dtype=np.float32)
        result[:, :heard.shape[1]] = heard
        out[...] = result.reshape(out.shape)


def _raw(channels: int, rate: int) -> list[str]:
    return ["-f", "f32le", "-ar", str(rate), "-ac", str(channels)]


def _planar(data: bytes, channels: int) -> np.ndarray:
    return np.frombuffer(data, dtype="<f4").reshape(-1, channels).T


class MP3Compressor(_Ffmpeg):
    """To MP3 and back, with LAME."""

    PARAMS = (("vbr_quality", 2.0, _finite(_range(0.0, 9.999, "VBR quality must be at least 0 and below 10."))),)
    NEEDS = ("-encoders", "libmp3lame", "encoder")

    def _render(self, audio: np.ndarray, channels: int, rate: int) -> np.ndarray:
        if rate not in _MP3_RATES:
            raise ValueError(f"MP3 does not support a sample rate of {rate} Hz.")
        led = np.concatenate([np.zeros((channels, _MP3_LEAD), dtype="<f4"), audio.astype("<f4")], axis=1)
        coded = self._run([*_raw(channels, rate), "-i", "pipe:0", "-c:a", "libmp3lame", "-q:a", f"{self.vbr_quality:.6g}",
                           "-write_xing", "0", "-id3v2_version", "0", "-f", "mp3", "pipe:1"], led.T.tobytes())
        decoded = self._run(["-f", "mp3", "-i", "pipe:0", *_raw(channels, rate), "pipe:1"], coded)
        heard = _planar(decoded, channels)[:, _MP3_LEAD + _MP3_DELAY:]
        # The old effect gave back 16-bit samples.
        return (np.clip(np.round(heard * 32767.0), -32768, 32767) / 32767.0).astype(np.float32)


def _read(audio: np.ndarray, step: float) -> np.ndarray:
    """`audio` read at `step` input samples per output sample."""
    out = np.zeros((audio.shape[0], round(audio.shape[1] / step)), dtype="<f4")
    for source, heard in zip(audio, out):
        source = np.ascontiguousarray(source)
        _library().pawfx_read(source.ctypes.data, len(source), heard.ctypes.data, len(heard), step)
    return out


class PitchShift(_Ffmpeg):
    """Pitch without length, with Rubber Band."""

    PARAMS = (("semitones", 0.0,
               _finite(_range(-72.0, 72.0, "Semitones of pitch must be a value between -72st and 72st."))),)
    NEEDS = ("-filters", "rubberband", "filter")

    def _render(self, audio: np.ndarray, channels: int, rate: int) -> np.ndarray:
        if not self.semitones:
            return audio
        # A second of silence after the signal brings the end of it out of the filter.
        trailed = np.concatenate([audio.astype("<f4"), np.zeros((channels, rate), dtype="<f4")], axis=1)
        pitch = 2.0 ** (self.semitones / 12.0)
        shift = f"rubberband=pitch={pitch!r}:pitchq=quality:channels=together"
        # Reading the signal slower first and only stretching it in FFmpeg keeps the old effect's treble, a kHz
        # more than the filter's own pitch setting keeps. Further down than this it no longer helps and takes
        # much memory.
        if -24 <= self.semitones < 0:
            trailed = _read(trailed, pitch)
            shift = f"rubberband=tempo={1.0 / pitch!r}:channels=together"
        shifted = self._run([*_raw(channels, rate), "-i", "pipe:0", "-af", shift, *_raw(channels, rate), "pipe:1"],
                            trailed.T.tobytes())
        return _planar(shifted, channels)


class Mix(Effect):
    """A parallel group. A song cannot put effects in it, so it gives silence."""

    PARAMS = ()

    def _process(self, audio, out, channels, frames, rate, reset) -> None:
        out[...] = 0.0


EFFECTS: dict[str, type[Effect]] = {cls.__name__: cls for cls in (
    Bitcrush, BrickwallLimiter, Chorus, Clipping, Compressor, Delay, Distortion, GSMFullRateCompressor, Gain,
    HighShelfFilter,
    HighpassFilter, Invert, LadderFilter, Limiter, LowShelfFilter, LowpassFilter, Mix, NoiseGate, PeakFilter,
    Phaser, Resample, Reverb, MP3Compressor, PitchShift)}

# The effects FFmpeg makes.
FFMPEG_EFFECTS = ("MP3Compressor", "PitchShift")


def require(name: str) -> None:
    """Raises MissingFfmpeg when the installed FFmpeg cannot make this effect."""
    EFFECTS[name]()._program()


def stage(name: str, params: dict) -> Any:
    """The effect a song's {"fx": name, ...} asks for, with its settings."""
    if name not in EFFECTS:
        raise AttributeError(f"Unknown effect '{name}'")
    return EFFECTS[name](**params)
