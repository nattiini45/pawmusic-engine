"""PawMusic's VST3 host, seen from Python.

load_plugin() starts Tools/pawhost (built here from source on first use) as a process of its own for one
plug-in instance, so a plug-in that crashes or hangs fails with PluginHostError and not with the engine.

    p = load_plugin(path)
    p.cutoff_hz = 800.0                                                      # named parameters
    out = p(midi_messages, duration=4.0, sample_rate=48000, buffer_size=64)  # instrument: (2, frames)
    wet = p(stereo, 48000)                                                   # effect: same shape as given

Without a Clock the plug-in prints the way songs always have: it is told 120 bpm, position 0 and stopped.
With one it is told the song, takes a restored sound over before anyone reads it, and its delay is
removed from what it prints. `start` is then the song frame of the first sample.

The host is built from Steinberg's MIT-licensed VST3 interfaces (Tools/pawhost/vst3/LICENSE.txt) by the
compiler in the pinned ziglang wheel; on Linux g++ or clang++ also do.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import importlib.util
import math
import os
import shutil
import struct
import subprocess as sp
import sys
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Any

import numpy as np

import plugin_params
import plugin_paths
import running_code
from layout import D

SOURCES = Path(__file__).resolve().parent / "pawhost"
TIMEOUT_ENV = "PAWMUSIC_VST_HOST_TIMEOUT"
CORES_ENV = "PAWMUSIC_BUILD_CORES"  # cores building the host may use; half of the machine's unless set
DEFAULT_TIMEOUT = 600.0
DEFAULT_BLOCK = 8192
LOAD_WAIT_S = 0.5  # what a restored sound is given to arrive, for plug-ins that load it on a thread of their own

_LOAD, _PARAMS, _TEXTS, _PARSE, _GET, _SET, _GET_STATE, _SET_STATE, _RENDER, _EFFECT, _EDITOR, _TEXT, _QUIT, _SONG = range(1, 15)
_STEPS = ("loading", "reading parameters", "reading parameter texts", "reading a value", "reading a parameter",
          "setting a parameter", "saving its sound", "loading a sound", "rendering", "processing audio",
          "showing its window", "reading a parameter text", "closing", "reading the song")
_NOTE_ON, _NOTE_OFF, _CONTROL, _PITCH, _AFTERTOUCH, _PROGRAM, _POLYTOUCH, _SYSEX = range(1, 9)
_WINDOWS = os.name == "nt"


class PluginHostError(RuntimeError):
    """A hosted plug-in refused a request, crashed or ran past its timeout."""


class PluginLoadError(PluginHostError, ImportError):
    """The file could not be loaded as a plug-in."""


@dataclasses.dataclass(frozen=True)
class Clock:
    """What a plug-in is told about the song. Positions are counted in quarter notes, as tempo is."""

    tempo: float
    numerator: int = 4
    denominator: int = 4
    loop: tuple[float, float] | None = None  # quarter notes from the song's start

    @property
    def bar_quarters(self) -> float:
        return self.numerator * 4.0 / self.denominator

    @property
    def bar_s(self) -> float:
        return self.bar_quarters * 60.0 / self.tempo

    def _payload(self) -> bytes:
        start, end = self.loop or (0.0, 0.0)
        return struct.pack("<diiBddd", self.tempo, self.numerator, self.denominator, self.loop is not None,
                           start, end, LOAD_WAIT_S)


# Building the host


def _compiler() -> list[str]:
    if importlib.util.find_spec("ziglang"):
        return [sys.executable, "-m", "ziglang", "c++"]
    if not _WINDOWS:
        found = shutil.which("g++") or shutil.which("clang++")
        if found:
            return [found]
    raise PluginHostError("PawMusic's plug-in host cannot be built: the pinned 'ziglang' package is not installed. "
                          "Run setup again.")


def _hash_sources() -> str:
    digest = hashlib.sha256()
    for path in sorted([Path(__file__), Path(plugin_params.__file__), *SOURCES.rglob("*")]):
        if path.is_file():
            digest.update(path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


_SOURCE_HASH = _hash_sources()


def source_hash() -> str:
    """Identifies the host that renders: part of the render-cache key. Taken when loaded."""
    return _SOURCE_HASH


_build_lock = threading.Lock()


def _limit_cores(process: sp.Popen) -> None:
    """Keep a build, and what it starts, on half of the machine's cores."""
    try:
        wanted = int(os.environ.get(CORES_ENV, ""))
    except ValueError:
        wanted = (os.cpu_count() or 2) // 2
    wanted = max(1, wanted)
    if hasattr(os, "sched_setaffinity"):
        with contextlib.suppress(ProcessLookupError):  # already finished
            os.sched_setaffinity(process.pid, sorted(os.sched_getaffinity(0))[:wanted])
    elif _WINDOWS:
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, *[ctypes.POINTER(ctypes.c_size_t)] * 2]
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        allowed, machine = ctypes.c_size_t(), ctypes.c_size_t()
        kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(allowed), ctypes.byref(machine))
        cores = [bit for bit in range(ctypes.sizeof(ctypes.c_size_t) * 8) if allowed.value >> bit & 1]
        mask = sum(1 << bit for bit in cores[:wanted])
        if not kernel.SetProcessAffinityMask(int(process._handle), mask) and process.poll() is None:
            raise ctypes.WinError(ctypes.get_last_error())


def _build(command: list[str], env: dict[str, str]) -> tuple[int, str]:
    """Run a compiler on a limited number of cores: (exit code, what it printed as errors)."""
    with sp.Popen(command, stdout=sp.DEVNULL, stderr=sp.PIPE, text=True, errors="replace", env=env,
                  creationflags=sp.CREATE_NO_WINDOW if _WINDOWS else 0) as process:
        try:
            _limit_cores(process)
            _, errors = process.communicate(timeout=900)
        except BaseException:
            process.kill()
            raise
    return process.returncode, errors


def install_built(partial: Path, target: Path) -> None:
    """Moves a fresh build into place. Another process that built the same code may already have
    loaded it as a DLL or executable, and on Windows a loaded file cannot be replaced; that build
    is the same code, so it stays."""
    try:
        os.replace(partial, target)
    except PermissionError:
        if not target.is_file():
            raise


def host_binary() -> Path:
    """The built host, compiling it first when the sources are new."""
    if sys.platform == "darwin":
        raise PluginHostError("PawMusic hosts VST3 plug-ins on Windows and Linux only.")
    folder = D / "pawhost" / source_hash()
    target = folder / ("pawhost.exe" if _WINDOWS else "pawhost")
    with _build_lock:
        if target.is_file():
            return target
        if _hash_sources() != _SOURCE_HASH:
            raise PluginHostError(running_code.UPDATED)
        folder.mkdir(parents=True, exist_ok=True)
        partial = folder / f"{target.name}.{os.getpid()}.partial{target.suffix}"
        units = [SOURCES / "pawhost.cpp", SOURCES / "iids.cpp", SOURCES / "vst3/pluginterfaces/base/coreiids.cpp"]
        libraries = ["-lole32", "-luser32", "-luuid"] if _WINDOWS else ["-ldl"]
        command = [*_compiler(), "-std=c++17", "-O2", "-I", str(SOURCES / "vst3"), *map(str, units),
                   "-o", str(partial), *libraries]
        cache = str(D / "pawhost" / "zig-cache")
        try:
            code, errors = _build(command, {**os.environ, "ZIG_LOCAL_CACHE_DIR": cache, "ZIG_GLOBAL_CACHE_DIR": cache})
            if code:
                raise PluginHostError(f"Building PawMusic's plug-in host failed: {errors[-2000:]}")
            install_built(partial, target)
        finally:
            partial.unlink(missing_ok=True)
            partial.with_suffix(".pdb").unlink(missing_ok=True)  # the compiler's debug file on Windows
        _drop_older_builds(folder, target.name)
    return target


def _drop_older_builds(folder: Path, binary: str) -> None:
    """Remove the compiler's cache and earlier hosts, but keep the last one: an install that goes back
    to the code it ran before finds its host again without building it."""
    others = [old for old in folder.parent.iterdir() if old != folder]
    builds = sorted((old for old in others if (old / binary).is_file()), key=lambda old: (old / binary).stat().st_mtime)
    for old in others:
        if old not in builds[-1:]:
            shutil.rmtree(old, ignore_errors=True)


# Talking to it


def _timeout() -> float:
    raw = os.environ.get(TIMEOUT_ENV, "")
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_TIMEOUT
    return value if math.isfinite(value) and value > 0 else DEFAULT_TIMEOUT


def _text(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<I", len(data)) + data


def _blob(data: bytes) -> bytes:
    return struct.pack("<I", len(data)) + data


class _Reader:
    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def take(self, size: int) -> bytes:
        chunk = self.data[self.at:self.at + size]
        if len(chunk) != size:
            raise PluginHostError("The plug-in host sent a damaged reply.")
        self.at += size
        return chunk

    def value(self, layout: str) -> Any:
        return struct.unpack("<" + layout, self.take(struct.calcsize("<" + layout)))[0]

    def blob(self) -> bytes:
        return self.take(self.value("I"))

    def text(self) -> str:
        return self.blob().decode("utf-8", "replace")


def _stop(process: sp.Popen, log: Any) -> None:
    if process.poll() is None:
        try:
            process.stdin.write(struct.pack("<IB", 1, _QUIT))
            process.stdin.close()
            process.wait(timeout=10.0)
        except (OSError, ValueError, sp.TimeoutExpired):
            process.kill()
            process.wait()
    for stream in (process.stdin, process.stdout, log):
        try:
            stream.close()
        except OSError:
            pass


class _Host:
    def __init__(self, label: str):
        self.label = label
        self.log = tempfile.TemporaryFile()
        self.process = sp.Popen([str(host_binary())], stdin=sp.PIPE, stdout=sp.PIPE, stderr=self.log,
                                creationflags=sp.CREATE_NO_WINDOW if _WINDOWS else 0)
        self.close = weakref.finalize(self, _stop, self.process, self.log)
        self.lock = threading.Lock()

    def ask(self, operation: int, payload: bytes = b"", timeout: float | None = -1.0) -> _Reader:
        """Send one request and wait for its reply; timeout None waits for as long as it takes."""
        step = _STEPS[operation - 1]
        expired = threading.Event()

        def expire() -> None:
            expired.set()
            self.process.kill()

        with self.lock:
            limit = _timeout() if timeout == -1.0 else timeout
            timer = threading.Timer(limit, expire) if limit is not None else None
            if timer:
                timer.daemon = True
                timer.start()
            try:
                self.process.stdin.write(struct.pack("<IB", len(payload) + 1, operation) + payload)
                self.process.stdin.flush()
                header = self.process.stdout.read(4)
                body = self.process.stdout.read(struct.unpack("<I", header)[0]) if len(header) == 4 else b""
            except (OSError, ValueError):
                header, body = b"", b""
            finally:
                if timer:
                    timer.cancel()
            if len(header) != 4 or len(body) != struct.unpack("<I", header)[0] or not body:
                self._failed(step, expired.is_set(), limit)
        reply = _Reader(body)
        if reply.value("B"):
            raise PluginHostError(reply.text())
        return reply

    def _failed(self, step: str, timed_out: bool, limit: float | None) -> None:
        if timed_out:
            self.process.wait()
            raise PluginHostError(f"{self.label} did not answer within {limit:g} s while {step}; the plug-in host was stopped.")
        try:
            code = self.process.wait(timeout=10.0)
        except sp.TimeoutExpired:
            self.process.kill()
            code = self.process.wait()
        self.log.seek(0)
        tail = self.log.read()[-400:].decode("utf-8", "replace").strip()
        raise PluginHostError(f"{self.label} crashed the plug-in host while {step} (exit {code})"
                              + (f": {tail}" if tail else "."))


def _read_texts(host: _Host, index: int) -> list[str]:
    reply = host.ask(_TEXTS, struct.pack("<I", index))
    return [reply.text() for _ in range(plugin_params.STEPS + 1)]


# The plug-in


def _midi(messages: Any, rate: float, frames: int) -> bytes:
    """Messages with absolute seconds in .time, as records in the order of their sample position."""
    records = []
    step = np.float32(rate)
    for message in messages:
        at = max(0, int(np.float32(message.time) * step))
        if at >= frames:
            continue
        kind, channel, data, value, extra = 0, getattr(message, "channel", 0), 0, 0, b""
        if message.type == "note_on" and message.velocity:
            kind, data, value = _NOTE_ON, message.note, message.velocity
        elif message.type in ("note_on", "note_off"):
            kind, data, value = _NOTE_OFF, message.note, message.velocity
        elif message.type == "control_change":
            kind, data, value = _CONTROL, message.control, message.value
        elif message.type == "pitchwheel":
            kind, value = _PITCH, message.pitch
        elif message.type == "aftertouch":
            kind, value = _AFTERTOUCH, message.value
        elif message.type == "program_change":
            kind, data = _PROGRAM, message.program
        elif message.type == "polytouch":
            kind, data, value = _POLYTOUCH, message.note, message.value
        elif message.type == "sysex":
            kind, extra = _SYSEX, bytes(message.data)
        if kind:
            records.append((at, struct.pack("<qBBBi", at, kind, channel, data, value) + _blob(extra)))
    records.sort(key=lambda record: record[0])
    return struct.pack("<I", len(records)) + b"".join(record for _, record in records)


def _preset(class_id: str, component: bytes, controller: bytes) -> bytes:
    chunks = [(b"Comp", component), (b"Cont", controller)]
    offset, entries = plugin_paths.PRESET_HEADER, b""
    for name, data in chunks:
        entries += struct.pack("<4sqq", name, offset, len(data))
        offset += len(data)
    header = struct.pack("<4si32sq", b"VST3", 1, class_id.encode("ascii"), offset)
    return header + b"".join(data for _, data in chunks) + b"List" + struct.pack("<i", len(chunks)) + entries


class Plugin:
    """One loaded plug-in. Its parameters are also attributes, by the names in .parameters."""

    def __init__(self, path: str | os.PathLike, plugin_name: str | None = None, clock: Clock | None = None):
        path = Path(path).resolve()
        if not path.exists():
            raise PluginLoadError(f"Unable to load plugin {path}: plugin file not found.")
        binary = plugin_paths.bundle_payload(path) if path.is_dir() else path
        host = _Host(path.stem)
        self.clock = clock
        try:
            if clock:
                host.ask(_SONG, clock._payload())
            reply = host.ask(_LOAD, _text(str(binary)) + _text(plugin_name or ""))
        except PluginHostError as exc:
            host.close()
            raise PluginLoadError(f"Unable to load plugin {path}: {exc}") from None
        self._host = host
        self.name, self.manufacturer_name, self.version = reply.text(), reply.text(), reply.text()
        self._class_id = reply.text()
        self.is_instrument = bool(reply.value("B"))
        self.is_effect = not self.is_instrument
        self.reported_latency_samples = reply.value("I")
        self.audio_inputs, self.audio_outputs = reply.value("I"), reply.value("I")
        host.label = self.name

        reply = host.ask(_PARAMS)
        described, numbers = [], []
        for _ in range(reply.value("I")):
            described.append((reply.text(), reply.text()))
            reply.value("i"), reply.value("i")
            numbers.append(reply.value("I"))
        # Bound to the host, not to this object, so that dropping a plug-in ends its process at once.
        texts = functools.partial(_read_texts, host)
        self.parameters = plugin_params.build(described, texts)
        self._by_number = plugin_params.by_number(described, numbers, self.parameters, texts)
        plugin_params.remember(binary, {name: self.number_of(name) for name in self.parameters})

    def __repr__(self) -> str:
        return f'<plugin_host.Plugin "{self.name}">'

    def close(self) -> None:
        self._host.close()

    def _parse(self, index: int, text: str) -> float | None:
        reply = self._host.ask(_PARSE, struct.pack("<I", index) + _text(text))
        understood, value = reply.value("B"), reply.value("d")
        return value if understood else None

    def number_of(self, name: str) -> int | None:
        """The plug-in's own fixed number of a named parameter."""
        param = self.parameters.get(name)
        if param is None:
            return None
        return next((number for number, known in self._by_number.items() if known is param), None)

    def resolve(self, name: str, number: int | None = None) -> str | None:
        """The parameter a song means, as a key for get_value and set_value, or None.

        A stored number decides, so a knob the maker renamed is still found. Without one the name
        does, and a name ending in #number reaches a knob that shares its title with another.
        """
        if number is None:
            if name in self.parameters:
                return name
            number = plugin_params.number_in(name)
        param = self._by_number.get(number)
        if param is None:
            return name if name in self.parameters else None
        return next((key for key, known in self.parameters.items() if known is param), f"#{number}")

    def _param(self, key: str) -> plugin_params.Param | None:
        parameters = self.__dict__.get("parameters", {})
        if key in parameters:
            return parameters[key]
        return self.__dict__.get("_by_number", {}).get(plugin_params.number_in(key))

    def get_value(self, key: str) -> Any:
        param = self._param(key)
        if param is None:
            raise AttributeError(key)
        param.type  # read the texts before the value they describe
        raw = self._host.ask(_GET, struct.pack("<I", param.index)).value("f")
        text = self._host.ask(_TEXT, struct.pack("<If", param.index, raw)).text()
        return param.value(raw, text)

    def set_value(self, key: str, value: Any) -> None:
        param = self._param(key)
        if param is None:
            raise AttributeError(key)
        raw = param.raw_for(value, self._parse)
        self._host.ask(_SET, struct.pack("<If", param.index, raw))

    def __getattr__(self, name: str) -> Any:
        if name not in self.__dict__.get("parameters", {}):
            raise AttributeError(name)
        return self.get_value(name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in self.__dict__.get("parameters", {}):
            object.__setattr__(self, name, value)
            return
        self.set_value(name, value)

    @property
    def preset_data(self) -> bytes:
        """The plug-in's whole sound as .vstpreset bytes."""
        reply = self._host.ask(_GET_STATE)
        component = reply.blob()
        return _preset(self._class_id, component, reply.blob())

    @preset_data.setter
    def preset_data(self, data: bytes) -> None:
        class_id, chunks = plugin_paths.parse_vstpreset(data)
        if class_id != self._class_id:
            raise ValueError(f"The preset is for VST3 class {class_id}, not {self.name} ({self._class_id}).")
        controller = chunks.get(b"Cont")
        self._host.ask(_SET_STATE, _blob(chunks[b"Comp"]) + struct.pack("<B", controller is not None)
                       + _blob(controller or b""))

    def show_editor(self) -> None:
        """Open the plug-in's window and return when it is closed."""
        self._host.ask(_EDITOR, timeout=None)

    def __call__(self, data: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(data, (list, tuple)):
            return self._render(data, *args, **kwargs)
        return self._process(data, *args, **kwargs)

    process = __call__

    def _render(self, messages: Any, duration: float, sample_rate: float, num_channels: int = 2,
                buffer_size: int = DEFAULT_BLOCK, reset: bool = True, start: int = 0) -> np.ndarray:
        if num_channels != 2:
            raise ValueError("PawMusic renders instruments in stereo.")
        frames = int(np.float32(duration) * np.float32(sample_rate))
        payload = struct.pack("<IdIB", frames, sample_rate, buffer_size, reset)
        if self.clock:
            payload += struct.pack("<q", start)
        reply = self._host.ask(_RENDER, payload + _midi(messages, sample_rate, frames))
        if not self.clock:
            return self._audio(reply, frames)
        audio, latency = self._timed_audio(reply)
        return audio[:, latency:latency + frames]

    def stream(self, audio: np.ndarray, sample_rate: float, *, start: int, reset: bool, flush: bool,
               buffer_size: int = DEFAULT_BLOCK) -> tuple[np.ndarray, int]:
        """One piece of a longer print through a timed effect: (what came out, the delay after it).

        Nothing is cut: with flush the output runs on until the delay has come out."""
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        payload = struct.pack("<IdIBqB", audio.shape[1], sample_rate, buffer_size, reset, start, flush)
        return self._timed_audio(self._host.ask(_EFFECT, payload + audio.tobytes()))

    def _timed_audio(self, reply: _Reader) -> tuple[np.ndarray, int]:
        latency, frames = reply.value("I"), reply.value("I")
        self.reported_latency_samples = latency
        return np.frombuffer(reply.take(frames * 8), dtype=np.float32).reshape(2, frames).copy(), latency

    def _process(self, audio: Any, sample_rate: float, buffer_size: int = DEFAULT_BLOCK,
                 reset: bool = True, start: int = 0) -> np.ndarray:
        audio = np.asarray(audio)
        if audio.dtype not in (np.float32, np.float64):
            raise TypeError("PawMusic processes 32-bit and 64-bit floating point audio only.")
        if audio.ndim != 2 or 2 not in audio.shape:
            raise ValueError(f"Plugin '{self.name}' takes stereo audio, not shape {audio.shape}.")
        planar = audio.shape[0] == 2
        stereo = np.ascontiguousarray(audio if planar else audio.T, dtype=np.float32)
        frames = stereo.shape[1]
        if self.clock:
            out, latency = self.stream(stereo, sample_rate, start=start, reset=reset, flush=reset, buffer_size=buffer_size)
            out = out[:, latency:latency + frames] if reset else out
        else:
            payload = struct.pack("<IdIB", frames, sample_rate, buffer_size, reset) + stereo.tobytes()
            out = self._audio(self._host.ask(_EFFECT, payload), frames)
        return out if planar else np.ascontiguousarray(out.T)

    def _audio(self, reply: _Reader, frames: int) -> np.ndarray:
        self.reported_latency_samples = reply.value("I")
        return np.frombuffer(reply.take(frames * 8), dtype=np.float32).reshape(2, frames).copy()


def load_plugin(path: str | os.PathLike, plugin_name: str | None = None, clock: Clock | None = None) -> Plugin:
    return Plugin(path, plugin_name, clock)


if __name__ == "__main__":
    print(host_binary())
