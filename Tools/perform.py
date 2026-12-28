"""Play MIDI through a PawMusic instrument, and run printed audio through a named effect chain.

play NAME INPUT.mid OUTPUT.wav [--preset P] [--set key=value ...]   48 kHz float stereo print of one instrument
chain NAME INPUT.wav OUTPUT.wav                                      a preset from presets/chains
list                                                                 instruments, their parameters and the presets

Instruments answer notes, velocity, wheel and controllers (1 vibrato, 2 breath, 11 expression, 64 pedal) in the
MIDI file; parameters hold for a whole print. Give the file time after the last note for the tail.
Notes land on their sample, but the wheel and the controllers reach an instrument once per processing block:
prints run in blocks of 64 frames (1.3 ms) so that drawn curves stay curves.
"""

import argparse
import json
import os
from pathlib import Path

import classic_fx
import mido
import numpy as np
import safe_save
import soundfile as sf
from layout import ROOT, D, fx, plugin, SetupNeeded, source_fingerprint
from plugin_host import load_plugin
from plugin_paths import trusted_file

S = 48000
BLOCK = 64  # frames per processing block: the grain of the wheel and the controllers
PRESETS = ROOT / "presets"


def messages(path):
    """Absolute-time messages of a MIDI file and its length in seconds."""
    out, t = [], 0.0
    safe_save.restore(Path(path))
    for msg in mido.MidiFile(str(path)):
        t += msg.time
        if not msg.is_meta:
            out.append(msg.copy(time=t))
    return out, t


def names():
    return sorted(d.name for d in (ROOT / "plugins").iterdir() if (d / (d.name + ".cpp")).is_file())


def preset(kind, name):
    file = PRESETS / kind / (name + ".json")
    if not file.is_file():
        raise FileNotFoundError(file)
    return json.loads(file.read_text(encoding="utf-8"))


def _last_build(name):
    """What `instruments.py build` last probed: the file, and the fingerprint of its sources."""
    last = json.loads((ROOT / "build" / (name + ".latest")).read_text(encoding="utf-8"))
    return ROOT / "build" / last["folder"] / plugin(name).relative_to(D / name), last.get("sources")


def where(name, sound=None):
    """The installed instrument as it plays at a sound revision (None: the newest), or the last probed
    build while it is still being voiced.

    A revision that plays a rebuild never gets another build in its place without a word: a build of the
    current sources stands in and is named, and otherwise setup is needed.
    """
    wanted, first = plugin(name, sound), plugin(name)
    if wanted.is_file():
        return wanted
    if sound is None or wanted == first:
        return first if first.is_file() else _last_build(name)[0]
    try:
        built, sources = _last_build(name)
    except FileNotFoundError:
        built, sources = None, None
    if built and built.is_file() and sources == source_fingerprint(name):
        import vst_host

        vst_host.warn(f"{name} plays your own build in {built.relative_to(ROOT).parts[1]} of build/, not the "
                      "released one. Run setup.cmd to add that.")
        return built
    raise SetupNeeded(f"The rebuilt {name} that sound {sound} plays isn't installed. Run setup.cmd.")


def instrument(name, binary=None, clock=None, **params):
    p = load_plugin(str(binary or where(name)), **({"clock": clock} if clock else {}))
    if not p.is_instrument:
        raise ValueError(name)
    for k, v in params.items():
        if k not in p.parameters:
            raise KeyError("%s has no parameter %s; it has %s" % (name, k, [q for q in p.parameters if "midi" not in q.lower()][:16]))
        setattr(p, k, v)
    return p


def play(name, msgs, seconds, params=None, binary=None, clock=None, defaults=None, optional=None):
    """msgs: mido messages with absolute seconds in .time, from the start of the song. Returns (frames, 2)
    float32. clock: what a plug-in that follows the song is told. defaults: knobs set when the plug-in has
    them and params doesn't name them. optional: knobs the track asks for that an earlier build may lack."""
    p = instrument(name, binary, clock=clock, **(params or {}))
    for key, value in (defaults or {}).items():
        if key in p.parameters and key not in (params or {}):
            setattr(p, key, value)
    if optional:
        import vst_host

        vst_host.set_optional(p, name, optional)
    out = p(sorted(msgs, key=lambda m: m.time), duration=float(seconds), sample_rate=S, num_channels=2, buffer_size=BLOCK, reset=True,
            **({"start": 0} if clock else {}))
    out = np.ascontiguousarray(out.T, dtype="f")
    if not np.isfinite(out).all():
        raise FloatingPointError(name)
    return out


def named_plugin_path(name):
    if name == "ValhallaSupermassive":
        return fx
    return next(f for f in (D / "Dragonfly").rglob(name + ".vst3") if f.is_file())


def _effect(path, clock):
    """A loaded effect plug-in, told the song when its channel prints the new way."""
    import vst_host

    p = load_plugin(str(path), **({"clock": clock} if clock else {}))
    vst_host.note_buses(p)
    return p


def _set_knobs(p, spec, label):
    """The stage's params, each found by the plug-in's fixed number for it when the song keeps one."""
    ids = spec.get("param_ids") or {}
    resolve = getattr(p, "resolve", None)
    for name, value in spec.get("params", {}).items():
        key = resolve(name, ids.get(name)) if callable(resolve) else (name if name in p.parameters else None)
        if key is None:
            raise KeyError("%s has no parameter %s" % (label, name))
        if callable(resolve):
            p.set_value(key, value)
        else:
            setattr(p, key, value)


def _load_sound(p, spec):
    """The stage's saved sound, restored before its named params as an instrument's is."""
    if "state" in spec:
        import vst_host

        vst_host.apply_state(p, spec)


def _vst(spec, clock=None):
    name = spec["vst"]
    p = _effect(named_plugin_path(name), clock)
    _load_sound(p, spec)
    _set_knobs(p, spec, name)
    return p


def plugin_path(spec):
    """The plug-in file of a vst_path stage, checked before anything is loaded or spawned."""
    path = Path(str(spec["vst_path"]))
    if not path.is_absolute():
        raise FileNotFoundError(f"plug-in path must be absolute: {path}")
    if path.anchor.startswith(chr(92) * 2):
        raise ValueError(f"refusing a network plug-in path: {path}")
    return trusted_file(path, "vst3", bundle=True)


def _vst_path(spec, clock=None):
    """An effect plug-in at an absolute path. It runs as the user: this is crash isolation, not a sandbox."""
    path = plugin_path(spec)
    p = _effect(path, clock)
    if getattr(p, "is_instrument", False):
        raise ValueError(f"{path.name} is an instrument, not an effect")
    _load_sound(p, spec)
    _set_knobs(p, spec, path.name)
    return p


def _stages_of(spec):
    if isinstance(spec, str):
        spec = preset("chains", spec)
    raw = spec.get("stages") if isinstance(spec, dict) else None
    if not isinstance(raw, list):
        raise TypeError("a chain needs a list of stages")
    for st in raw:
        if not isinstance(st, dict):
            raise TypeError(f"a chain stage must be an object, got {type(st).__name__}")
    return raw


def needs_host(spec):
    """True when a chain loads a plug-in from a caller-supplied path, so it has to run in a process of its own."""
    hosted = False
    for st in _stages_of(spec):
        if "vst_path" in st:
            plugin_path(st)
            hosted = True
    return hosted


def stages(spec, clock=None):
    out = []
    for st in _stages_of(spec):
        if "vst_path" in st:
            out.append(_vst_path(st, clock))
        elif "vst" in st:
            out.append(_vst(st, clock))
        else:
            out.append(classic_fx.stage(st["fx"], {k: v for k, v in st.items() if k != "fx"}))
    return out


def chain_in_process(spec, x):
    """spec: preset name or dict. x: (frames, 2). The print keeps its length; pad the input for a tail."""
    if isinstance(spec, str):
        spec = preset("chains", spec)
    y = np.ascontiguousarray(np.asarray(x, dtype="f").T)
    lead = int(spec.get("warm", 0.0) * S)
    if lead:
        y = np.concatenate([np.zeros((2, lead), "f"), y], axis=1)
    for st in stages(spec):
        y = st(y, S, reset=True)
    y = y[:, lead:]
    if not np.isfinite(y).all():
        raise FloatingPointError(spec.get("name", "chain"))
    return np.ascontiguousarray(y.T, dtype="f")


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"{type(o).__name__} is not JSON serialisable")


def run_host(spec, x, timeout=600.0):
    """Run a chain in a process of its own, so a plug-in that crashes or hangs fails the chain instead of the caller.

    The plug-in still runs as this user with this environment: isolation from crashes and hangs, not a sandbox.
    A print is written to a temporary float WAV in full, so a very long print needs that much free temp space.
    """
    import subprocess as sp
    import sys
    import tempfile
    import vst_host

    if isinstance(spec, str):
        spec = preset("chains", spec)
    needs_host(spec)  # checks every stage and plug-in path before anything is spawned
    y = np.ascontiguousarray(np.asarray(x, dtype="f"))
    tmp = tempfile.mkdtemp(prefix="pawmusic-vst-")
    try:
        request = Path(tmp) / "chain.json"
        source = Path(tmp) / "in.wav"
        target = Path(tmp) / "out.wav"
        log = Path(tmp) / "host.log"
        said = Path(tmp) / "notes.json"
        request.write_text(
            json.dumps(
                {"stages": spec["stages"], "daw": spec.get("daw"), "warm": spec.get("warm", 0.0), "name": spec.get("name", "chain"),
                 "notes": str(said)},
                default=_json_default,
            ),
            encoding="utf-8",
        )
        sf.write(str(source), y, S, subtype="FLOAT")
        kwargs = {"creationflags": sp.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        with log.open("wb") as sink:
            cp = sp.Popen(
                [sys.executable, "-B", str(Path(__file__).with_name("fx_host.py")), str(request), str(source), str(target)],
                stdout=sink, stderr=sp.STDOUT, **kwargs,
            )
            try:
                cp.wait(timeout=timeout)
            except sp.TimeoutExpired:
                vst_host._terminate_process_tree(cp)
                raise RuntimeError(f"effect host timed out after {timeout:g} s") from None
        tail = log.read_bytes()[-400:].decode("utf-8", "replace").strip()
        if cp.returncode != 0 or not target.is_file():
            raise RuntimeError(f"effect host failed (exit {cp.returncode}): {tail}")
        if said.is_file():
            for message in json.loads(said.read_text(encoding="utf-8")):
                vst_host.warn(message)
        try:
            out, rate = sf.read(str(target), always_2d=True, dtype="float32")
        except Exception as exc:
            raise RuntimeError(f"effect host wrote an unreadable result: {exc}") from None
    finally:
        vst_host._remove_tree(Path(tmp))
    if rate != S or out.shape != y.shape or not np.isfinite(out).all():
        raise RuntimeError(f"effect host returned {rate} Hz {out.shape}, expected {S} Hz {y.shape}")
    return out


def chain(spec, x, timeout=600.0):
    """A chain that loads a plug-in from a path runs in a process of its own; every other chain runs here."""
    if needs_host(spec):
        return run_host(spec, x, timeout=timeout)
    return chain_in_process(spec, x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("play")
    a.add_argument("name", choices=names())
    a.add_argument("midi", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--preset")
    a.add_argument("--set", nargs="*", default=[])
    b = sub.add_parser("chain")
    b.add_argument("name")
    b.add_argument("input", type=Path)
    b.add_argument("output", type=Path)
    sub.add_parser("list")
    args = ap.parse_args()
    if args.cmd == "list":
        for n in names():
            try:
                p = instrument(n)
            except Exception as e:  # not installed in this runtime
                print(n, "not installed:", type(e).__name__)
                continue
            own = {k: str(getattr(p, k)) for k in p.parameters if "midi" not in k.lower() and k not in ("bypass", "program")}
            print(n, own)
        for kind in sorted(d.name for d in PRESETS.iterdir() if d.is_dir()):
            print(kind, sorted(f.stem for f in (PRESETS / kind).rglob("*.json")))
    elif args.cmd == "play":
        if args.output.exists():
            raise FileExistsError(args.output)
        params = dict(preset("instruments", args.preset)["params"]) if args.preset else {}
        for item in args.set:
            k, v = item.split("=", 1)
            params[k] = float(v)
        msgs, seconds = messages(args.midi)
        out = play(args.name, msgs, seconds, params)
        sf.write(str(args.output), out, S, subtype="FLOAT")
        print(args.output, out.shape, "peak", float(abs(out).max()))
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        x, s = sf.read(str(args.input), always_2d=True, dtype="float32")
        if s != S or x.shape[1] != 2:
            raise ValueError(f"The input must be a stereo {S} Hz audio file.")
        y = chain(args.name, x)
        sf.write(str(args.output), y, S, subtype="FLOAT")
        print(args.output, y.shape, "peak", float(abs(y).max()))
