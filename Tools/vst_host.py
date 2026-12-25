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

Saved plug-in sound (VST3 state recall)
---------------------------------------
Named parameters do not hold most of a synth's sound: patches, wavetables,
modulation and samples live in the plug-in's own state. A VST3 track keeps that
state as engine["state"] (.vstpreset bytes, checksum and VST3 class id; see
plugin_paths.py). Every render loads the state first, then the named params on
top, in the isolated child and in-process alike. A damaged or altered state, or
a state saved by a different plug-in, fails the track with a named error before
the plug-in renders. An unknown param name is ignored with a warning that names
it, except by capture, which refuses it.

Capture a sound into a track (runs the plug-in in an isolated child):

  python -B Tools/vst_host.py capture SONG TRACK --preset SOUND.vstpreset
  python -B Tools/vst_host.py capture SONG TRACK --editor     (Windows/macOS: tweak in the
                                                             plug-in's window, close it to save)
  python -B Tools/vst_host.py export-state SONG TRACK OUT.vstpreset
  python -B Tools/vst_host.py forget-state SONG TRACK [--drop-invalid]

capture starts from the track's current sound and params, folds those params
into the saved sound (engine["params"] becomes empty; forget-state restores
them), and prints JSON with the class id, size and checksum stored. export-state
works without the plug-in installed. forget-state first checks the restored params
against the installed plug-in in a child and changes nothing if one no longer fits;
--drop-invalid forgets anyway and lists what it dropped. Render with --vst-host process (the
Studio default) or in-process; both recall the same sound.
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
import plugin_paths
from child_process import system_tool
import time
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator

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


class PluginStateError(ValueError):
    """A saved plug-in sound or a named parameter does not fit the loaded plug-in."""


def _class_id(plugin: Any) -> str:
    class_id, _ = plugin_paths.parse_vstpreset(plugin.preset_data)
    return class_id


def _describe(plugin: Any) -> dict[str, str]:
    return {
        "name": str(getattr(plugin, "name", "") or ""),
        "manufacturer": str(getattr(plugin, "manufacturer_name", "") or ""),
        "version": str(getattr(plugin, "version", "") or ""),
    }


_NOTES: ContextVar[list[str] | None] = ContextVar("pawmusic_vst_notes", default=None)


@contextmanager
def collect_notes() -> Iterator[list[str]]:
    """Gather the warnings given while plug-ins load, so a render can repeat them."""
    notes: list[str] = []
    token = _NOTES.set(notes)
    try:
        yield notes
    finally:
        _NOTES.reset(token)


def _note(message: str) -> None:
    print(f"Warning: {message}", file=sys.stderr)
    notes = _NOTES.get()
    if notes is not None and message not in notes:
        notes.append(message)


def apply_params(plugin: Any, params: dict[str, Any] | None, *, strict: bool = False) -> None:
    """Set named parameters. A name the plug-in does not have has no effect: warn, or refuse if strict."""
    params = dict(params or {})
    known = getattr(plugin, "parameters", None)
    if isinstance(known, dict):
        unknown = sorted(key for key in params if key not in known)
        if unknown:
            import difflib

            close = sorted({m for key in unknown for m in difflib.get_close_matches(key, list(known), n=3)})
            sample = ", ".join(close or sorted(known)[:12]) or "none"
            message = (f"Unknown parameter(s) for {getattr(plugin, 'name', 'the plug-in')}: {', '.join(unknown)}. "
                       f"{'Did you mean' if close else 'Known names include'}: {sample}")
            if strict:
                raise PluginStateError(message)
            _note(f"{message}. Ignored.")
    for key, value in params.items():
        setattr(plugin, key, value)


def apply_state(plugin: Any, engine: dict[str, Any]) -> None:
    """Restore engine["state"] into a freshly loaded plug-in, after checking it belongs to it."""
    data = plugin_paths.state_bytes(engine)
    if data is None:
        return
    saved = engine["state"]["class_id"]
    loaded = _class_id(plugin)
    if loaded != saved:
        who = engine["state"]["plugin"].get("name") or "another plug-in"
        raise PluginStateError(
            f"Saved sound belongs to VST3 class {saved} ({who}), but {getattr(plugin, 'name', 'this plug-in')} "
            f"is class {loaded}; capture the sound again or point the track at the right plug-in."
        )
    try:
        plugin.preset_data = data
    except Exception as exc:
        raise PluginStateError(f"{getattr(plugin, 'name', 'The plug-in')} refused its saved sound: {exc}") from None


def load_configured(engine: dict[str, Any], *, strict: bool = False) -> Any:
    """Load a track's trusted VST3, restore its saved sound, then apply its named params."""
    import pedalboard

    engine = plugin_paths.checked_engine(engine)
    plugin = pedalboard.load_plugin(str(engine["path"]))
    apply_state(plugin, engine)
    apply_params(plugin, engine.get("params"), strict=strict)
    return plugin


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

    name = request.get("rack_name")
    if name:
        plugin = pedalboard.load_plugin(str(plugin_paths.rack_file(name)))
        for key, value in (request.get("params") or {}).items():
            setattr(plugin, key, value)
    else:
        engine = request.get("engine") or {"path": request.get("path"), "params": request.get("params")}
        plugin = load_configured({**engine, "type": "vst3"})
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
    try:
        if request.get("mode") == "capture":
            return _capture_child(request)
        if request.get("mode") == "check-params":
            return _check_params_child(request)
        if request.get("mode") != "vst3":
            raise ValueError(f"Unsupported host request mode {request.get('mode')!r}")
        with collect_notes() as notes:
            raw = _render_plugin(request)
        if notes:
            Path(request["notes"]).write_text(json.dumps(notes), encoding="utf-8")
    except PluginStateError as exc:
        if request.get("error"):
            Path(request["error"]).write_text(str(exc), encoding="utf-8")
            return 3
        raise
    sf.write(str(request["output"]), raw, S, subtype="FLOAT")
    return 0


def _capture_child(request: dict[str, Any]) -> int:
    """Child side of capture: start from the track's sound, change it, write the new .vstpreset."""
    plugin = load_configured(request["engine"], strict=True)
    preset = request.get("preset")
    if preset:
        data = Path(preset).read_bytes()
        if len(data) > plugin_paths.MAX_STATE_BYTES:
            raise PluginStateError(f"Preset is larger than {plugin_paths.MAX_STATE_BYTES} bytes.")
        class_id, _ = plugin_paths.parse_vstpreset(data)
        if class_id != _class_id(plugin):
            raise PluginStateError(f"Preset is for VST3 class {class_id}, not {plugin.name} ({_class_id(plugin)}).")
        try:
            plugin.preset_data = data
        except Exception as exc:
            raise PluginStateError(f"{plugin.name} refused the preset: {exc}") from None
    elif request.get("editor"):
        plugin.show_editor()
    state = plugin_paths.make_state(plugin.preset_data, _describe(plugin), request["engine"].get("params"))
    Path(request["output"]).write_text(json.dumps(state), encoding="utf-8")
    return 0


def _terminate_process_tree(proc: sp.Popen) -> None:
    """Stop the host child and anything it started, so a hang cannot outlive the timeout."""
    if os.name == "nt":
        try:
            sp.run(
                [system_tool("taskkill.exe"), "/F", "/T", "/PID", str(proc.pid)],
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


def _run_child(tmp_path: Path, payload: dict[str, Any], timeout_s: float) -> None:
    """Run one host request in a child process; raise unless it wrote payload["output"]."""
    request_path = tmp_path / "request.json"
    target = Path(payload["output"])
    log = tmp_path / "host.log"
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
    refused = tmp_path / "error.txt"
    if refused.is_file():
        raise VstHostError(f"VST host refused the track: {refused.read_text(encoding='utf-8')[:LOG_TAIL_BYTES * 2]}")
    if returncode != 0 or not target.is_file():
        detail = f" (exit {returncode})"
        if tail:
            detail += f": {tail}"
        raise VstHostError(f"VST host failed{detail}")
    said = tmp_path / "notes.json"
    if said.is_file():
        for message in json.loads(said.read_text(encoding="utf-8")):
            _note(message)


def run_vst3_track(
    engine: dict[str, Any],
    messages: list[Any],
    duration_s: float,
    timeout: float | None = None,
    *,
    rack_name: str | None = None,
) -> np.ndarray:
    """Render a VST3 track's raw plug-in output in a child process.

    engine: the track's engine object, with "path" and optional "params".
    messages: mido messages with absolute seconds in .time.
    duration_s: print length requested from the plug-in, same as in-process.
    Returns (frames, 2) float32 in the plug-in's own frame count; the caller
    places and trims it exactly as it does the in-process result.
    """
    timeout_s = resolve_timeout(timeout)
    if rack_name:
        path = plugin_paths.rack_file(rack_name)
    else:
        engine = plugin_paths.checked_engine({**engine, "type": "vst3"})
        path = Path(engine["path"])
    tmp_path = Path(tempfile.mkdtemp(prefix="pawmusic-vst-"))
    try:
        target = tmp_path / "out.wav"
        payload = {
            "mode": "vst3",
            "path": str(path),
            "rack_name": rack_name,
            "params": dict(engine.get("params") or {}),
            "engine": None if rack_name else engine,
            "messages": _messages_to_json(messages),
            "duration_s": float(duration_s),
            "sample_rate": S,
            "num_channels": 2,
            "buffer_size": BLOCK,
            "output": str(target),
            "error": str(tmp_path / "error.txt"),
            "notes": str(tmp_path / "notes.json"),
        }
        _run_child(tmp_path, payload, timeout_s)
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


def _vst3_track(song_dir: Path, track_id: str) -> dict[str, Any]:
    import project

    track = project.get_track(project.load_song(Path(song_dir)), track_id)
    engine = track.get("engine") or {}
    if not isinstance(engine, dict) or engine.get("type") != "vst3":
        raise ValueError(f"Track '{track_id}' does not play a VST3 plug-in.")
    return engine


def _store_engine(song_dir: Path, track_id: str, read: dict[str, Any], engine: dict[str, Any]) -> None:
    """Save a plug-in child's result only if the track still holds the engine it started from."""
    import project

    with project.song_edit(Path(song_dir)):
        if _vst3_track(song_dir, track_id) != read:
            raise ValueError(f"Track '{track_id}' changed while the plug-in was working. Nothing was saved; run it again.")
        project.update_track(Path(song_dir), track_id, engine=engine)


def capture_sound(
    song_dir: Path,
    track_id: str,
    *,
    preset: Path | None = None,
    editor: bool = False,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Store the plug-in's current sound in the track, starting from its saved sound and params.

    preset: a .vstpreset for this plug-in; editor: open the plug-in's own window and save on close.
    The plug-in runs in a child process. Returns a summary of the stored state.
    """
    import project

    if bool(preset) == bool(editor):
        raise ValueError("Choose exactly one of a .vstpreset file or the plug-in editor.")
    engine = _vst3_track(song_dir, track_id)
    request: dict[str, Any] = {"mode": "capture", "engine": plugin_paths.checked_engine(engine), "editor": bool(editor)}
    folded = sorted(engine.get("params") or {})
    if preset:
        source = Path(preset).resolve(strict=True)
        if source.suffix.lower() != ".vstpreset" or not source.is_file():
            raise ValueError("Choose a .vstpreset file.")
        if source.stat().st_size > plugin_paths.MAX_STATE_BYTES:
            raise ValueError(f"Preset is larger than {plugin_paths.MAX_STATE_BYTES} bytes.")
        request["preset"] = str(source)
    tmp_path = Path(tempfile.mkdtemp(prefix="pawmusic-vst-"))
    try:
        request["output"] = str(tmp_path / "state.json")
        request["error"] = str(tmp_path / "error.txt")
        _run_child(tmp_path, request, resolve_timeout(timeout))
        state = json.loads(Path(request["output"]).read_text(encoding="utf-8"))
    finally:
        _remove_tree(tmp_path)
    plugin_paths.state_bytes({"state": state})
    # What earlier captures folded in stays, so forgetting the sound restores it too.
    saved = engine.get("state")
    earlier = saved.get("params") if isinstance(saved, dict) else None
    if isinstance(earlier, dict):
        state["params"] = {**earlier, **state["params"]}
    # The captured state already holds every parameter value, including edits made after the
    # old overrides were applied; keeping the overrides would revert those edits on reopen.
    _store_engine(song_dir, track_id, engine, {**engine, "params": {}, "state": state})
    return {**{key: state[key] for key in ("class_id", "plugin", "sha256", "bytes")}, "params_folded_into_state": folded}


def export_sound(song_dir: Path, track_id: str, target: Path) -> dict[str, Any]:
    """Write the track's saved sound as a .vstpreset other VST3 hosts can load."""
    data = plugin_paths.state_bytes(_vst3_track(song_dir, track_id))  # the plug-in need not be installed
    if data is None:
        raise ValueError(f"Track '{track_id}' has no saved plug-in sound.")
    target = Path(target)
    if target.suffix.lower() != ".vstpreset":
        raise ValueError("Export to a .vstpreset file.")
    with target.open("xb") as sink:
        sink.write(data)
    return {"path": str(target), "bytes": len(data)}


def _param_value(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, (str, int, bool))


def forget_sound(
    song_dir: Path,
    track_id: str,
    *,
    drop_invalid: bool = False,
    timeout: float | None = None,
) -> list[str]:
    """Return the track to the plug-in's default sound plus the named params it had before capture.

    The params folded into the saved sound are checked against the installed plug-in in an
    isolated child first. If any is malformed, no longer exposed or refused by the plug-in,
    nothing is written unless drop_invalid is set; then those are dropped and returned.
    Explicit params on the track are kept as they are.
    """
    import project

    engine = _vst3_track(song_dir, track_id)
    state = engine.get("state")
    folded = state.get("params") if isinstance(state, dict) else None
    folded = folded if isinstance(folded, dict) else {}
    explicit = dict(engine.get("params") or {})
    base = plugin_paths.checked_engine({k: v for k, v in engine.items() if k != "state"})
    invalid = {str(key): "not a parameter name with a single value" for key, value in folded.items()
               if key not in explicit and not (isinstance(key, str) and _param_value(value))}
    candidates = {key: value for key, value in folded.items() if key not in explicit and str(key) not in invalid}
    if candidates:
        tmp_path = Path(tempfile.mkdtemp(prefix="pawmusic-vst-"))
        try:
            request = {"mode": "check-params", "engine": {**base, "params": {}}, "params": candidates,
                       "output": str(tmp_path / "check.json"), "error": str(tmp_path / "error.txt")}
            _run_child(tmp_path, request, resolve_timeout(timeout))
            invalid.update(json.loads(Path(request["output"]).read_text(encoding="utf-8"))["invalid"])
        finally:
            _remove_tree(tmp_path)
    if invalid and not drop_invalid:
        listed = "; ".join(f"{key} ({why})" for key, why in sorted(invalid.items()))
        raise PluginStateError(
            f"Forgetting the saved sound would restore params the installed plug-in rejects: {listed}. "
            "Nothing was changed. Keep the saved sound, or run forget-state with --drop-invalid to forget it "
            "without those params (export-state first keeps a copy of the sound)."
        )
    kept = {key: value for key, value in candidates.items() if key not in invalid}
    _store_engine(song_dir, track_id, engine,
                  {**{k: v for k, v in engine.items() if k != "state"}, "params": {**kept, **explicit}})
    return sorted(invalid)


def _check_params_child(request: dict[str, Any]) -> int:
    """Child side of forget: which folded params the installed plug-in does not accept."""
    plugin = load_configured(request["engine"])
    known = plugin.parameters
    invalid: dict[str, str] = {}
    for key, value in request["params"].items():
        if key not in known:
            invalid[key] = "the plug-in has no parameter with this name"
            continue
        try:
            setattr(plugin, key, value)
        except Exception as exc:
            invalid[key] = f"refused by the plug-in: {str(exc)[:200]}"
    Path(request["output"]).write_text(json.dumps({"invalid": invalid}), encoding="utf-8")
    return 0


def cli_main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="vst_host.py", description="Save and recall a VST3 track's sound.")
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="store the plug-in's sound in the track")
    cap.add_argument("song")
    cap.add_argument("track")
    how = cap.add_mutually_exclusive_group(required=True)
    how.add_argument("--preset", type=Path, help="a .vstpreset saved for this plug-in")
    how.add_argument("--editor", action="store_true", help="open the plug-in window; closing it saves")
    cap.add_argument("--timeout", type=float, default=None, help="seconds before the host is stopped")
    exp = sub.add_parser("export-state", help="write the track's saved sound as a .vstpreset")
    exp.add_argument("song")
    exp.add_argument("track")
    exp.add_argument("output", type=Path)
    forget = sub.add_parser("forget-state", help="drop the track's saved sound")
    forget.add_argument("song")
    forget.add_argument("track")
    forget.add_argument("--drop-invalid", action="store_true",
                        help="forget even if some saved params no longer fit the plug-in; they are dropped and listed")
    forget.add_argument("--timeout", type=float, default=None, help="seconds before the host is stopped")
    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            result = capture_sound(Path(args.song), args.track, preset=args.preset, editor=args.editor, timeout=args.timeout)
        elif args.command == "export-state":
            result = export_sound(Path(args.song), args.track, args.output)
        else:
            dropped = forget_sound(Path(args.song), args.track, drop_invalid=args.drop_invalid, timeout=args.timeout)
            result = {"forgotten": args.track, "dropped_invalid_params": dropped}
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({"ok": True, **result}))
    return 0


COMMANDS = ("capture", "export-state", "forget-state")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
        raise SystemExit(cli_main(sys.argv[1:]))
    raise SystemExit(child_main(sys.argv))
