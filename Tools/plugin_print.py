"""Which way each channel's plug-ins are printed, what they are told about the song, and how its knobs are kept.

A channel is a track, a return or the master. Without the "plugin_print" field its plug-ins print the way
songs always have: they are told 120 bpm, position 0 and stopped, and their delay is only partly removed.
With 2 they hear the song, take a saved sound over before they print, and their delay is removed. A channel
gets 2 when it gets its first plug-in or a captured sound. One that already has plug-ins keeps the old way
until someone switches it, so that it keeps its sound.
"""

from __future__ import annotations

import contextlib
import dataclasses
from pathlib import Path
from typing import Any

import plugin_host
import plugin_params
import plugin_paths

KEY = "plugin_print"
OLD, NEW = 1, 2
WAY = NEW  # what a new plug-in channel gets
MASTER, RETURN = "master", "return:"


def _chain(channel: dict) -> list:
    chain = channel.get("fx", channel.get("chain"))
    if isinstance(chain, str):
        import daw
        import perform

        try:
            chain = daw.BUILTIN_CHAINS[chain] if chain in daw.BUILTIN_CHAINS else perform.preset("chains", chain)["stages"]
        except (OSError, ValueError, KeyError):
            return []
    return [stage for stage in chain or [] if isinstance(stage, dict)]


def _hosted_engine(channel: dict) -> dict | None:
    engine = channel.get("engine")
    return engine if isinstance(engine, dict) and engine.get("type") == "vst3" else None


def has_plugins(channel: dict | None) -> bool:
    """Whether the channel plays a plug-in from another maker."""
    channel = channel or {}
    return bool(_hosted_engine(channel)) or any("vst" in stage or "vst_path" in stage for stage in _chain(channel))


def way(channel: dict) -> int:
    return NEW if channel.get(KEY) == NEW else OLD


def check(value: Any) -> int:
    if value not in (OLD, NEW) or isinstance(value, bool):
        raise ValueError(f"{KEY} is {OLD} (the old way) or {NEW} (the new way)")
    return value


def mark(channel: dict, before: dict | None = None) -> None:
    """Choose the way for a channel about to be saved; before is what it was, or what it copies."""
    before = before or {}
    if KEY in channel:
        check(channel[KEY])
    elif has_plugins(before):
        if KEY in before:
            channel[KEY] = before[KEY]
    elif has_plugins(channel):
        channel[KEY] = before.get(KEY, WAY)


def song_clock(song: dict) -> plugin_host.Clock:
    """The song's time as plug-ins are told it. Timing added for them reads bar lengths from here."""
    signature = song.get("time_signature", [4, 4])
    clock = plugin_host.Clock(float(song["bpm"]), int(signature[0]), int(signature[1]))
    loop = song.get("loop") or {}
    if not loop.get("enabled"):
        return clock
    end = loop["end_bar"] if loop.get("end_bar") is not None else song["bars"]
    bar = clock.bar_quarters
    return dataclasses.replace(clock, loop=(float(loop.get("start_bar", 0)) * bar, float(end) * bar))


def clock(song: dict, channel: dict) -> plugin_host.Clock | None:
    """What the channel's plug-ins are told, or None for the old way."""
    return song_clock(song) if way(channel) == NEW and has_plugins(channel) else None


def channels(song: dict) -> dict[str, dict]:
    found = dict(song.get("tracks") or {})
    for bus, spec in (song.get("returns") or {}).items():
        found[RETURN + bus] = spec
    found[MASTER] = song.get("master") or {}
    return found


def track_clock(song_dir: Path, track: dict) -> plugin_host.Clock | None:
    """clock() for a track of the saved song: its tempo, meter and loop."""
    if way(track) != NEW or not has_plugins(track):
        return None
    import project

    return song_clock(project.load_song(Path(song_dir)))


def status(song: dict) -> dict[str, int]:
    """{channel: way} for every channel that has plug-ins."""
    return {name: way(channel) for name, channel in channels(song).items() if has_plugins(channel)}


def switch(song_dir: Path, name: str, value: int) -> dict[str, int]:
    """Print a channel's plug-ins the other way. One undo step; a locked track is refused."""
    import project

    check(value)
    with project.song_edit(Path(song_dir)):
        song = project.load_song(Path(song_dir))
        channel = channels(song).get(name)
        if not has_plugins(channel):
            raise ValueError(f"'{name}' has no plug-in of another maker.")
        if name in (song.get("tracks") or {}):
            project.update_track(Path(song_dir), name, **{KEY: value})
        else:
            channel[KEY] = value
            project.save_song(Path(song_dir), song)
    return {name: value}


# ---- knobs by their fixed numbers ------------------------------------------


def _plugin_file(spec: dict) -> Path | None:
    """The plug-in a spec with named params loads, if it may be loaded here."""
    try:
        if "vst" in spec:
            import perform

            return perform.named_plugin_path(spec["vst"])
        value = spec.get("vst_path") or spec.get("path")
        return plugin_paths.trusted_file(value, "vst3", bundle=True) if value else None
    except (OSError, ValueError, RuntimeError, StopIteration):
        return None


def _numbers(spec: dict) -> dict[str, int]:
    """{name: fixed number} of the plug-in a spec loads; loads it once if it was never loaded here."""
    path = _plugin_file(spec)
    if path is None or not path.exists():
        return {}
    try:
        binary = plugin_paths.bundle_payload(path) if path.is_dir() else path
        found = plugin_params.known(binary)
        if found is None:
            plugin_host.load_plugin(path).close()
            found = plugin_params.known(binary)
    except (OSError, ValueError, RuntimeError, ImportError):
        return {}
    return found or {}


def _specs(channel: dict) -> list[dict]:
    """Everything on a channel that names a plug-in's knobs."""
    stages = channel.get("fx", channel.get("chain"))
    listed = [stage for stage in stages if isinstance(stage, dict)] if isinstance(stages, list) else []
    engine = _hosted_engine(channel)
    return ([engine] if engine else []) + [stage for stage in listed if "vst" in stage or "vst_path" in stage]


def _file_of(spec: dict) -> Any:
    return spec.get("vst") or spec.get("vst_path") or spec.get("path")


def learn(*channel_like: dict) -> None:
    """Load, once ever, the plug-ins whose knobs are about to be saved. Call without the song's lock."""
    for channel in channel_like:
        for spec in _specs(channel):
            if spec.get("params"):
                _numbers(spec)


def pin(channel: dict, before: dict | None = None) -> None:
    """Keep each named knob's fixed number beside its name, in place; a number once kept stays."""
    earlier = _specs(before or {})

    def pinned(spec: dict) -> dict:
        params = spec.get("params")
        same = next((old for old in earlier if _file_of(old) == _file_of(spec)), {})
        ids = {**(same.get("param_ids") or {}), **(spec.get("param_ids") or {})}
        if isinstance(params, dict) and params:
            numbers = None
            for name in params:
                if name not in ids and plugin_params.number_in(name) is None:
                    numbers = _numbers(spec) if numbers is None else numbers
                    if numbers.get(name) is not None:
                        ids[name] = numbers[name]
            ids = {name: number for name, number in ids.items() if name in params}
        else:
            ids = {}
        kept = {key: value for key, value in spec.items() if key != "param_ids"}
        if ids:
            kept["param_ids"] = ids
        return kept

    specs = {id(spec): pinned(spec) for spec in _specs(channel)}
    if id(channel.get("engine")) in specs:
        channel["engine"] = specs[id(channel["engine"])]
    key = "fx" if "fx" in channel else "chain"
    stages = channel.get(key)
    if not isinstance(stages, list):
        return
    channel[key] = stages = [specs.get(id(stage), stage) for stage in stages]
    automation = channel.get("automation")
    if not isinstance(automation, dict) or not automation.get("fx"):
        return
    lanes = []
    for lane in automation["fx"]:
        index = lane.get("stage") if isinstance(lane, dict) else None
        stage = stages[index] if isinstance(index, int) and 0 <= index < len(stages) else None
        if isinstance(stage, dict) and ("vst" in stage or "vst_path" in stage) and isinstance(lane.get("param"), str):
            number = lane.get("param_id")
            if number is None:
                number = (stage.get("param_ids") or {}).get(lane["param"])
            if number is None and plugin_params.number_in(lane["param"]) is None:
                with contextlib.suppress(KeyError):
                    number = _numbers(stage)[lane["param"]]
            if number is not None:
                lane = {**lane, "param_id": number}
        lanes.append(lane)
    channel["automation"] = {**automation, "fx": lanes}
