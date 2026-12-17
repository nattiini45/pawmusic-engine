"""Host a VST3 plug-in in a process of its own.

The DAW renders a track whose engine is {"type": "vst3", ...} in-process by
default. Set PAWMUSIC_VST_HOST=process (or pass --vst-host process, or
render_song(..., vst_host_mode="process")) to run that plug-in in a child
process instead, so a plug-in that crashes or hangs fails only its own track.
PAWMUSIC_VST_HOST=in-process is the documented fallback and the default.

python -B Tools/vst_host.py REQUEST.json

The child is an implementation detail of run_vst3_track(): the request names the
plug-in, its parameters, the track's MIDI messages at absolute seconds and the
print duration. The child writes a 48 kHz stereo float WAV of the plug-in's raw
frames; the caller places and trims them exactly as it does the in-process
result, so the same song can be rendered both ways and compared.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

S = 48000
BLOCK = 64
MODES = ("in-process", "process")
DEFAULT_MODE = "in-process"
MODE_ENV = "PAWMUSIC_VST_HOST"
TIMEOUT_ENV = "PAWMUSIC_VST_HOST_TIMEOUT"
DEFAULT_TIMEOUT = 600.0
LOG_TAIL_BYTES = 400


class VstHostError(RuntimeError):
    """A hosted plug-in failed, crashed or ran past its timeout."""


def resolve_mode(explicit: str | None = None) -> tuple[str, str]:
    """Return (mode, source): the argument, then PAWMUSIC_VST_HOST, else in-process."""
    if explicit is not None:
        raw, source = explicit, "argument"
    elif MODE_ENV in os.environ:
        raw, source = os.environ[MODE_ENV], f"environment:{MODE_ENV}"
    else:
        return DEFAULT_MODE, "default"
    mode = str(raw).strip().lower()
    if mode not in MODES:
        raise ValueError(f"Unknown VST host mode {raw!r}; choose one of {', '.join(MODES)}")
    return mode, source


def resolve_timeout(explicit: float | str | None = None) -> float:
    """Return the child-process timeout in seconds: the argument, then the environment."""
    if explicit is not None:
        raw = explicit
    elif TIMEOUT_ENV in os.environ:
        raw = os.environ[TIMEOUT_ENV]
    else:
        return DEFAULT_TIMEOUT
    if isinstance(raw, bool):
        raise ValueError(f"VST host timeout must be a positive number of seconds, got {raw!r}")
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"VST host timeout must be a positive number of seconds, got {raw!r}") from None
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError(f"VST host timeout must be a positive number of seconds, got {raw!r}")
    return timeout


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def _messages_to_json(messages: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for message in messages:
        if hasattr(message, "dict"):
            out.append(message.dict())
        elif isinstance(message, dict):
            out.append(dict(message))
        else:
            raise TypeError(f"Unsupported MIDI message {type(message).__name__}")
    return out


def _render_plugin(request: dict[str, Any]) -> np.ndarray:
    """Child side: load the plug-in and play the messages exactly as the in-process path does."""
    import mido
    import pedalboard

    plugin = pedalboard.load_plugin(str(request["path"]))
    for key, value in (request.get("params") or {}).items():
        setattr(plugin, key, value)
    messages = [mido.Message(**message) for message in request["messages"]]
    num_channels = int(request["num_channels"])
    out = plugin(
        messages,
        duration=float(request["duration_s"]),
        sample_rate=int(request["sample_rate"]),
        num_channels=num_channels,
        buffer_size=int(request["buffer_size"]),
        reset=True,
    )
    raw = np.ascontiguousarray(np.asarray(out).T, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != num_channels:
        shape = np.asarray(out).shape
        raise RuntimeError(f"plug-in returned shape {shape}, expected ({num_channels}, frames)")
    return raw


def child_main(argv: list[str]) -> int:
    if len(argv) != 2:
        sys.stderr.write(__doc__)
        return 2
    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    if request.get("mode") != "vst3":
        raise ValueError(f"Unsupported host request mode {request.get('mode')!r}")
    raw = _render_plugin(request)
    sf.write(str(request["output"]), raw, S, subtype="FLOAT")
    return 0


def _terminate_process_tree(proc: sp.Popen) -> None:
    """Stop the host child and anything it started, so a hang cannot outlive the timeout."""
    if os.name == "nt":
        try:
            sp.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=sp.DEVNULL,
                stderr=sp.DEVNULL,
                creationflags=sp.CREATE_NO_WINDOW,
            )
        except OSError:
            if proc.poll() is None:
                proc.kill()
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            if proc.poll() is None:
                proc.kill()
    try:
        proc.wait(timeout=10.0)
    except sp.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5.0)
        except sp.TimeoutExpired:
            warnings.warn("Plug-in host did not exit after being killed", RuntimeWarning, stacklevel=2)


def _remove_tree(path: Path) -> None:
    """Remove the temporary directory without masking the host's own error if a handle lingers."""
    for attempt in range(5):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            if attempt == 4:
                shutil.rmtree(path, ignore_errors=True)
            else:
                time.sleep(0.05)


def run_vst3_track(
    engine: dict[str, Any],
    messages: list[Any],
    duration_s: float,
    timeout: float | None = None,
) -> np.ndarray:
    """Render a VST3 track's raw plug-in output in a child process.

    engine: the track's engine object, with "path" and optional "params".
    messages: mido messages with absolute seconds in .time.
    duration_s: print length requested from the plug-in, same as in-process.
    Returns (frames, 2) float32 in the plug-in's own frame count; the caller
    places and trims it exactly as it does the in-process result.
    """
    timeout_s = resolve_timeout(timeout)
    if not engine.get("path"):
        raise VstHostError("VST host requires an instrument path")
    tmp_path = Path(tempfile.mkdtemp(prefix="pawmusic-vst-"))
    try:
        request_path = tmp_path / "request.json"
        target = tmp_path / "out.wav"
        log = tmp_path / "host.log"
        payload = {
            "mode": "vst3",
            "path": str(engine["path"]),
            "params": dict(engine.get("params") or {}),
            "messages": _messages_to_json(messages),
            "duration_s": float(duration_s),
            "sample_rate": S,
            "num_channels": 2,
            "buffer_size": BLOCK,
            "output": str(target),
        }
        request_path.write_text(json.dumps(payload, default=_json_default), encoding="utf-8")
        kwargs = {"creationflags": sp.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        with log.open("wb") as sink:
            proc = sp.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), str(request_path)],
                stdout=sink,
                stderr=sp.STDOUT,
                **kwargs,
            )
            try:
                returncode = proc.wait(timeout=timeout_s)
            except sp.TimeoutExpired:
                _terminate_process_tree(proc)
                raise VstHostError(f"VST host timed out after {timeout_s:g} s") from None
        tail = log.read_bytes()[-LOG_TAIL_BYTES:].decode("utf-8", "replace").strip()
        if returncode != 0 or not target.is_file():
            detail = f" (exit {returncode})"
            if tail:
                detail += f": {tail}"
            raise VstHostError(f"VST host failed{detail}")
        try:
            out, rate = sf.read(str(target), always_2d=True, dtype="float32")
        except Exception as exc:
            raise VstHostError(f"VST host wrote an unreadable result: {exc}") from None
    finally:
        _remove_tree(tmp_path)
    if rate != S:
        raise VstHostError(f"VST host returned {rate} Hz, expected {S} Hz")
    if out.ndim != 2 or out.shape[1] != 2:
        channels = out.shape[1] if out.ndim == 2 else out.shape
        raise VstHostError(f"VST host returned {channels} channels, expected 2")
    if not len(out) or not np.isfinite(out).all():
        raise VstHostError("VST host returned empty or non-finite audio")
    return np.ascontiguousarray(out, dtype=np.float32)


if __name__ == "__main__":
    raise SystemExit(child_main(sys.argv))
