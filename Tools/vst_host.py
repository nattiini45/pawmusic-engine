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
state as engine["state"], and an effect stage with a vst_path keeps it as
stage["state"] (checksum and VST3 class id in song.json, the .vstpreset bytes in
the song folder's patches/; see plugin_paths.py). Every render loads the state
first, then the named params on top, in the isolated child and in-process alike. A damaged or altered state, or
a state saved by a different plug-in, fails the track with a named error before
the plug-in renders. An unknown param name is ignored with a warning that names
it, except by capture, which refuses it.

Capture a sound into a track (runs the plug-in in an isolated child):

  python -B Tools/vst_host.py capture SONG TRACK --preset SOUND.vstpreset
  python -B Tools/vst_host.py capture SONG TRACK --editor     (Windows/macOS: tweak in the
                                                             plug-in's window, close it to save)
  python -B Tools/vst_host.py export-state SONG TRACK OUT.vstpreset
  python -B Tools/vst_host.py forget-state SONG TRACK [--drop-invalid]

For an effect, name its channel (a track, return:NAME or master) and add --stage N,
counted from 0, to any of the three.

  python -B Tools/vst_host.py print-way SONG [CHANNEL old|new]

A channel (a track, return:NAME or master) prints its plug-ins the old way or the new way, stored as
"plugin_print" 1 or 2 (see plugin_print.py). The new way tells each plug-in the song's tempo, meter,
position, play state and loop, takes a saved sound over before printing, and removes the plug-in's
delay. A channel gets it with its first plug-in, and a captured sound gets it too; a channel saved
before keeps the old way, and its sound, until print-way switches it.

capture starts from the track's current sound and params, folds those params
into the saved sound (its "params" become empty; forget-state restores
them), and prints JSON with the class id, size and checksum stored. export-state
works without the plug-in installed. forget-state first checks the restored params
against the installed plug-in in a child and changes nothing if one no longer fits;
--drop-invalid forgets anyway and lists what it dropped. Render with --vst-host process (the
Studio default) or in-process; both recall the same sound.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import plugin_host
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


def warn(message: str) -> None:
    """Say a render's warning now and keep it for the cached stem."""
    _note(message)


def _note(message: str) -> None:
    print(f"Warning: {message}", file=sys.stderr)
    notes = _NOTES.get()
    if notes is not None and message not in notes:
        notes.append(message)


def set_optional(plugin: Any, name: str, knobs: dict[str, Any]) -> None:
    """Set the knobs the installed build has, and say which it lacks."""
    for key, value in knobs.items():
        if key in plugin.parameters:
            setattr(plugin, key, value)
        else:
            warn(f"The installed {name} has no '{key}' setting yet, so the track plays without it; update PawMusic's instruments.")


def apply_params(plugin: Any, params: dict[str, Any] | None, *, strict: bool = False,
                 ids: dict[str, int] | None = None) -> None:
    """Set parameters. ids holds the plug-in's fixed number for a name, which decides over the name.

    A parameter the plug-in does not have has no effect: warn, or refuse if strict."""
    params = dict(params or {})
    ids = ids or {}
    known = getattr(plugin, "parameters", None)
    keys = {name: name for name in params}
    resolve = getattr(plugin, "resolve", None)
    if isinstance(known, dict):
        if callable(resolve):
            keys = {name: resolve(name, ids.get(name)) for name in params}
            gone = sorted(name for name, key in keys.items()
                          if key == name and ids.get(name) is not None and plugin.number_of(name) != ids[name])
            if gone:
                _note(f"{getattr(plugin, 'name', 'The plug-in')} no longer has the stored number of "
                      f"{', '.join(gone)}; used the name instead.")
        unknown = sorted(key for key in params if (keys[key] is None if callable(resolve) else key not in known))
        if unknown:
            import difflib

            close = sorted({m for key in unknown for m in difflib.get_close_matches(key, list(known), n=3)})
            sample = ", ".join(close or sorted(known)[:12]) or "none"
            message = (f"Unknown parameter(s) for {getattr(plugin, 'name', 'the plug-in')}: {', '.join(unknown)}. "
                       f"{'Did you mean' if close else 'Known names include'}: {sample}")
            if strict:
                raise PluginStateError(message)
            _note(f"{message}. Ignored.")
    for name, value in params.items():
        if not callable(resolve):
            setattr(plugin, name, value)
        elif keys[name] is not None:
            plugin.set_value(keys[name], value)


def note_buses(plugin: Any) -> None:
    """Say which of a plug-in's outputs and inputs PawMusic does not use yet."""
    name = getattr(plugin, "name", "The plug-in")
    outputs = getattr(plugin, "audio_outputs", 1)
    if outputs > 1:
        _note(f"{name} has {outputs} audio outputs. Only the first stereo pair is printed; the others are not used yet.")
    main_input = 0 if getattr(plugin, "is_instrument", False) else 1
    if getattr(plugin, "audio_inputs", main_input) > main_input:
        _note(f"{name} has a sidechain input. Nothing is fed to it yet.")


def _component(preset: bytes) -> bytes:
    return plugin_paths.parse_vstpreset(preset)[1][b"Comp"]


def take_sound(plugin: Any, data: bytes) -> str:
    """Give the plug-in a sound and say what it holds afterwards, for a plug-in that was told the song.

    "exact": the very sound. "unchanged": what it held before, so it did not take it. "rewritten": neither,
    as when a plug-in saves a sound in its own words.
    """
    before = _component(plugin.preset_data)
    plugin.preset_data = data
    held = _component(plugin.preset_data)
    if held == _component(data):
        return "exact"
    return "unchanged" if held == before else "rewritten"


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
        if getattr(plugin, "clock", None) is None:
            plugin.preset_data = data
        elif take_sound(plugin, data) == "unchanged":
            _note(f"{getattr(plugin, 'name', 'The plug-in')} did not take over its saved sound, so this print "
                  "does not have it. Capture the sound again.")
    except Exception as exc:
        raise PluginStateError(f"{getattr(plugin, 'name', 'The plug-in')} refused its saved sound: {exc}") from None


def load_configured(engine: dict[str, Any], *, strict: bool = False, clock: Any = None) -> Any:
    """Load a track's trusted VST3, restore its saved sound, then apply its named params.

    clock: a plugin_host.Clock for a channel that prints the new way; None prints as songs always have.
    """
    engine = plugin_paths.checked_engine(engine)
    plugin = plugin_host.load_plugin(str(engine["path"]), **({"clock": clock} if clock else {}))
    note_buses(plugin)
    apply_state(plugin, engine)
    apply_params(plugin, engine.get("params"), strict=strict, ids=engine.get("param_ids"))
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

    name = request.get("rack_name")
    where = {}
    if name:
        clock = request.get("clock")
        if clock:
            clock = plugin_host.Clock(**clock)
            where = {"start": int(request["origin"])}
        plugin = plugin_host.load_plugin(str(plugin_paths.rack_file(name, request.get("sound"))),
                                         **({"clock": clock} if clock else {}))
        for key, value in (request.get("defaults") or {}).items():
            if key in plugin.parameters:
                setattr(plugin, key, value)
        for key, value in (request.get("params") or {}).items():
            setattr(plugin, key, value)
        set_optional(plugin, name, request.get("optional") or {})
    else:
        engine = request.get("engine") or {"path": request.get("path"), "params": request.get("params")}
        clock = request.get("clock")
        if clock:
            clock = plugin_host.Clock(**clock)
            where = {"start": int(request["origin"])}
        plugin = load_configured({**engine, "type": "vst3"}, clock=clock)
    messages = [mido.Message(**message) for message in request["messages"]]
    num_channels = int(request["num_channels"])
    out = plugin(
        messages,
        duration=float(request["duration_s"]),
        sample_rate=int(request["sample_rate"]),
        num_channels=num_channels,
        buffer_size=int(request["buffer_size"]),
        reset=True,
        **where,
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
            with collect_notes() as notes:
                status = _capture_child(request)
            if notes and request.get("notes"):
                Path(request["notes"]).write_text(json.dumps(notes), encoding="utf-8")
            return status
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


def _confirm(engine: dict[str, Any], clock: Any, plugin: Any, took: str | None) -> str:
    """Whether the sound about to be saved is the one that was loaded: "" or why that cannot be shown."""
    if took == "exact":
        return ""
    if took == "unchanged":
        raise PluginStateError(f"{plugin.name} did not take the preset over, so the sound it would save is not "
                               "the preset. Nothing was saved.")
    saved = plugin.preset_data
    again = plugin_host.load_plugin(str(engine["path"]), clock=clock)
    again.preset_data = saved
    if _component(again.preset_data) == _component(saved):
        return ""
    return (f"{plugin.name} saves this sound differently each time it is loaded, so PawMusic cannot confirm that "
            "the saved sound is the loaded one. Compare one print with the plug-in's own window.")


def _capture_child(request: dict[str, Any]) -> int:
    """Child side of capture: start from the track's sound, change it, write the new .vstpreset."""
    clock = plugin_host.Clock(**request["clock"]) if request.get("clock") else None
    plugin = load_configured(request["engine"], strict=True, **({"clock": clock} if clock else {}))
    preset = request.get("preset")
    effect = request.get("effect")
    if effect and getattr(plugin, "is_instrument", False):
        raise PluginStateError(f"{plugin.name} is an instrument, not an effect.")
    took = None
    if preset:
        data = Path(preset).read_bytes()
        if len(data) > plugin_paths.MAX_STATE_BYTES:
            raise PluginStateError(f"Preset is larger than {plugin_paths.MAX_STATE_BYTES} bytes.")
        class_id, _ = plugin_paths.parse_vstpreset(data)
        if class_id != _class_id(plugin):
            raise PluginStateError(f"Preset is for VST3 class {class_id}, not {plugin.name} ({_class_id(plugin)}).")
        try:
            if clock:
                took = take_sound(plugin, data)
            else:
                plugin.preset_data = data
        except Exception as exc:
            raise PluginStateError(f"{plugin.name} refused the preset: {exc}") from None
    elif request.get("editor"):
        plugin.show_editor()
        # A knob reaches the processor, and so the saved state, only with the next audio block.
        if effect:
            plugin(np.zeros((2, BLOCK), dtype=np.float32), S, reset=False)
        else:
            plugin([], duration=0.01, sample_rate=S, reset=False)
    unconfirmed = _confirm(request["engine"], clock, plugin, took) if clock else ""
    params = request["engine"].get("params") or {}
    stored, number_of = request["engine"].get("param_ids") or {}, getattr(plugin, "number_of", lambda _n: None)
    # A knob's number can be 0.
    ids = {name: number for name in params
           if (number := stored[name] if name in stored else number_of(name)) is not None}
    state = plugin_paths.make_state(plugin.preset_data, _describe(plugin), params, ids)
    if unconfirmed:
        Path(request["unconfirmed"]).write_text(unconfirmed, encoding="utf-8")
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
    sound: int | None = None,
    clock: Any = None,
    origin: int = 0,
) -> np.ndarray:
    """Render a VST3 track's raw plug-in output in a child process.

    engine: the track's engine object, with "path" and optional "params".
    messages: mido messages with absolute seconds in .time.
    duration_s: print length requested from the plug-in, same as in-process.
    sound: for a rack_name, the sound revision whose build of it plays (None: the newest installed).
    clock, origin: for a track that prints the new way, what the plug-in is told and the song frame of the first sample.
    Returns (frames, 2) float32 in the plug-in's own frame count; the caller
    places and trims it exactly as it does the in-process result.
    """
    timeout_s = resolve_timeout(timeout)
    if rack_name:
        path = plugin_paths.rack_file(rack_name, sound)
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
            "sound": sound,
            "params": dict(engine.get("params") or {}),
            "engine": None if rack_name else engine,
            "defaults": dict(engine.get("defaults") or {}),
            "optional": dict(engine.get("optional") or {}),
            "messages": _messages_to_json(messages),
            "duration_s": float(duration_s),
            "sample_rate": S,
            "num_channels": 2,
            "buffer_size": BLOCK,
            "output": str(target),
            "error": str(tmp_path / "error.txt"),
            "notes": str(tmp_path / "notes.json"),
        }
        if clock:
            payload.update(clock=dataclasses.asdict(clock), origin=int(origin))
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


def _store_engine(song_dir: Path, track_id: str, read: dict[str, Any], engine: dict[str, Any], **fields: Any) -> None:
    """Save a plug-in child's result only if the track still holds the engine it started from."""
    import project

    with project.song_edit(Path(song_dir)):
        if _vst3_track(song_dir, track_id) != read:
            raise ValueError(f"Track '{track_id}' changed while the plug-in was working. Nothing was saved; run it again.")
        project.update_track(Path(song_dir), track_id, engine=engine, **fields)


def _effect_stage(song: dict[str, Any], channel: str, index: int) -> tuple[dict, list, dict[str, Any]]:
    """(the channel, its chain, the stage) of one effect plug-in that can keep a saved sound."""
    import plugin_print

    spec = plugin_print.channels(song).get(channel)
    if spec is None:
        raise ValueError(f"Unknown channel '{channel}'; name a track, return:NAME or master.")
    chain = spec.get("chain" if channel.startswith(plugin_print.RETURN) else "fx") or []
    if not isinstance(chain, list):
        raise ValueError(f"'{channel}' uses the chain preset '{chain}'. Write its stages into the song first.")
    if not 0 <= index < len(chain):
        raise ValueError(f"'{channel}' has no effect stage {index}; it has {len(chain)}, counted from 0.")
    stage = chain[index]
    if not isinstance(stage, dict) or "vst_path" not in stage:
        raise ValueError(f"Effect stage {index} of '{channel}' is not a plug-in named by its file (vst_path), "
                         "so it keeps no saved sound.")
    return spec, chain, stage


def _as_engine(stage: dict[str, Any]) -> dict[str, Any]:
    """An effect stage in the shape the plug-in loader takes."""
    return {"type": "vst3", "path": stage["vst_path"], "params": dict(stage.get("params") or {}),
            **{key: stage[key] for key in ("state", "param_ids") if key in stage}}


def _sound_holder(song_dir: Path, channel: str, stage: int | None) -> dict[str, Any]:
    """What keeps the saved sound: a track's instrument, or one effect stage of a channel."""
    import project

    if stage is None:
        return _vst3_track(song_dir, channel)
    return _as_engine(_effect_stage(project.load_song(Path(song_dir)), channel, stage)[2])


def _store_sound(song_dir: Path, channel: str, stage: int | None, read: dict[str, Any], engine: dict[str, Any],
                 **fields: Any) -> None:
    """_store_engine for an instrument or an effect stage."""
    import plugin_print
    import project

    if stage is None:
        _store_engine(song_dir, channel, read, engine, **fields)
        return
    root = Path(song_dir)
    with project.song_edit(root):
        song = project.load_song(root)
        spec, chain, held = _effect_stage(song, channel, stage)
        if _as_engine(held) != read:
            raise ValueError(f"'{channel}' changed while the plug-in was working. Nothing was saved; run it again.")
        keys = ("params", "state", "param_ids")
        chain = list(chain)
        chain[stage] = {**{k: v for k, v in held.items() if k not in keys}, **{k: engine[k] for k in keys if k in engine}}
        if channel in song["tracks"]:
            project.update_track(root, channel, fx=chain, **fields)
        else:
            spec["chain" if channel.startswith(plugin_print.RETURN) else "fx"] = chain
            spec.update(fields)
            project.save_song(root, song)


def capture_sound(
    song_dir: Path,
    track_id: str,
    *,
    stage: int | None = None,
    preset: Path | None = None,
    editor: bool = False,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Store the plug-in's current sound in the song, starting from its saved sound and params.

    track_id: a track, and with stage also return:NAME or master; stage: an effect stage, counted
    from 0, instead of the track's instrument.
    preset: a .vstpreset for this plug-in; editor: open the plug-in's own window and save on close.
    The plug-in runs in a child process. Returns a summary of the stored state.
    """
    import plugin_print
    import project

    if bool(preset) == bool(editor):
        raise ValueError("Choose exactly one of a .vstpreset file or the plug-in editor.")
    engine = _sound_holder(song_dir, track_id, stage)
    # A newly captured sound prints the new way, and is captured that way.
    clock = plugin_print.song_clock(project.load_song(Path(song_dir)))
    saved = engine.get("state")
    lost = isinstance(saved, dict) and "data" not in saved  # its file is gone; capturing again is the way back
    start = {k: v for k, v in engine.items() if k != "state"} if lost else engine
    request: dict[str, Any] = {"mode": "capture", "engine": plugin_paths.checked_engine(start), "editor": bool(editor),
                               "clock": dataclasses.asdict(clock), "effect": stage is not None}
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
        request["unconfirmed"] = str(tmp_path / "unconfirmed.txt")
        request["notes"] = str(tmp_path / "notes.json")
        with collect_notes() as notes:
            _run_child(tmp_path, request, resolve_timeout(timeout))
        state = json.loads(Path(request["output"]).read_text(encoding="utf-8"))
        unconfirmed = Path(request["unconfirmed"])
        unconfirmed = unconfirmed.read_text(encoding="utf-8") if unconfirmed.is_file() else ""
    finally:
        _remove_tree(tmp_path)
    plugin_paths.state_bytes({"state": state})
    # What earlier captures folded in stays, so forgetting the sound restores it too.
    earlier = saved.get("params") if isinstance(saved, dict) else None
    if isinstance(earlier, dict):
        state["params"] = {**earlier, **state["params"]}
        ids = {**(saved.get("param_ids") or {}), **state.get("param_ids", {})}
        if ids:
            state["param_ids"] = ids
    # The captured state already holds every parameter value, including edits made after the
    # old overrides were applied; keeping the overrides would revert those edits on reopen.
    kept = {key: value for key, value in engine.items() if key != "param_ids"}
    _store_sound(song_dir, track_id, stage, engine, {**kept, "params": {}, "state": state},
                 plugin_print=plugin_print.WAY)
    if lost:
        notes.append("The earlier saved sound file was missing, so the capture started from the plug-in's default.")
    for message in notes:
        if message not in (unconfirmed,):
            warn(message)
    result = {**{key: state[key] for key in ("class_id", "plugin", "sha256", "bytes")}, "params_folded_into_state": folded,
              "sound_confirmed": not unconfirmed, "prints": "new way"}
    if unconfirmed or notes:
        result["warnings"] = ([unconfirmed] if unconfirmed else []) + list(notes)
    return result


def export_sound(song_dir: Path, track_id: str, target: Path, *, stage: int | None = None) -> dict[str, Any]:
    """Write a saved sound as a .vstpreset other VST3 hosts can load."""
    data = plugin_paths.state_bytes(_sound_holder(song_dir, track_id, stage))  # the plug-in need not be installed
    if data is None:
        raise ValueError(f"'{track_id}' has no saved plug-in sound there.")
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
    stage: int | None = None,
) -> list[str]:
    """Return the track to the plug-in's default sound plus the named params it had before capture.

    The params folded into the saved sound are checked against the installed plug-in in an
    isolated child first. If any is malformed, no longer exposed or refused by the plug-in,
    nothing is written unless drop_invalid is set; then those are dropped and returned.
    Explicit params on the track are kept as they are.
    """
    engine = _sound_holder(song_dir, track_id, stage)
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
                       "ids": state.get("param_ids") or {},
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
    restored = {**{k: v for k, v in engine.items() if k != "state"}, "params": {**kept, **explicit}}
    ids = {name: number for name, number in {**((state or {}).get("param_ids") or {}), **(engine.get("param_ids") or {})}.items()
           if name in restored["params"]}
    if ids:
        restored["param_ids"] = ids
    _store_sound(song_dir, track_id, stage, engine, restored)
    return sorted(invalid)


def _check_params_child(request: dict[str, Any]) -> int:
    """Child side of forget: which folded params the installed plug-in does not accept."""
    plugin = load_configured(request["engine"])
    invalid: dict[str, str] = {}
    resolve = getattr(plugin, "resolve", None)
    for key, value in request["params"].items():
        target = resolve(key, (request.get("ids") or {}).get(key)) if resolve else (key if key in plugin.parameters else None)
        if target is None:
            invalid[key] = "the plug-in has no parameter with this name"
            continue
        try:
            plugin.set_value(target, value) if resolve else setattr(plugin, target, value)
        except Exception as exc:
            invalid[key] = f"refused by the plug-in: {str(exc)[:200]}"
    Path(request["output"]).write_text(json.dumps({"invalid": invalid}), encoding="utf-8")
    return 0


def cli_main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="vst_host.py", description="Save and recall a VST3 track's sound.")
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="store the plug-in's sound in the song")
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
    for command in (cap, exp, forget):
        command.add_argument("--stage", type=int, default=None,
                             help="an effect stage, counted from 0, of a track, return:NAME or master, "
                                  "instead of the track's instrument")
    way = sub.add_parser("print-way", help="see or choose how a channel's plug-ins are printed")
    way.add_argument("song")
    way.add_argument("channel", nargs="?", help="a track, return:NAME or master")
    way.add_argument("way", nargs="?", choices=("old", "new"))
    args = parser.parse_args(argv)
    try:
        if args.command == "print-way":
            import plugin_print
            import project

            if args.way:
                plugin_print.switch(Path(args.song), args.channel, plugin_print.NEW if args.way == "new" else plugin_print.OLD)
            ways = plugin_print.status(project.load_song(Path(args.song)))
            result = {"channels": {name: "new" if value == plugin_print.NEW else "old" for name, value in ways.items()}}
        elif args.command == "capture":
            result = capture_sound(Path(args.song), args.track, stage=args.stage, preset=args.preset,
                                   editor=args.editor, timeout=args.timeout)
        elif args.command == "export-state":
            result = export_sound(Path(args.song), args.track, args.output, stage=args.stage)
        else:
            dropped = forget_sound(Path(args.song), args.track, drop_invalid=args.drop_invalid, timeout=args.timeout,
                                   stage=args.stage)
            result = {"forgotten": args.track, "dropped_invalid_params": dropped}
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({"ok": True, **result}))
    return 0


COMMANDS = ("capture", "export-state", "forget-state", "print-way")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
        raise SystemExit(cli_main(sys.argv[1:]))
    raise SystemExit(child_main(sys.argv))
