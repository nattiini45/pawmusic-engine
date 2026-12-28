import os
from pathlib import Path
from child_process import run_child

from layout import ROOT, D, cfg, config

X = ROOT / "work"
import mido
import numpy as np
import soundfile as sf

S = 48000
lm = D / "LMMS/lmms.exe"
sfz = D / "sfizz/bin/Release/sfizz_render.exe"


def midi(path, rows, seconds):
    md = mido.MidiFile(type=0, ticks_per_beat=960)
    tr = mido.MidiTrack()
    md.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    events = []
    for start, key, dur, vel in rows:
        events.extend(
            [
                (round(start * 1920), int(vel), int(key)),
                (round((start + dur) * 1920), 0, int(key)),
            ]
        )
    before = 0
    for tick, vel, key in sorted(events):
        tr.append(
            mido.Message(
                "note_on" if vel else "note_off",
                note=key,
                velocity=vel,
                time=tick - before,
            )
        )
        before = tick
    tr.append(
        mido.Message(
            "control_change",
            control=123,
            value=0,
            time=max(0, round(seconds * 1920) - before),
        )
    )
    tr.append(mido.MetaMessage("end_of_track", time=0))
    md.save(path)


def instrument(bank, path, wav):
    import ctypes as c

    library = sfz.parent / "sfizz.dll"
    name = Path(bank).name
    try:
        lib = c.CDLL(str(library))
    except OSError as exc:
        state = "could not be started; a file it needs may be missing" if library.is_file() else "is not installed in this Studio"
        raise RuntimeError(f"The SFZ sampler (sfizz) {state}. Run setup.cmd again.") from exc
    vp = c.c_void_p
    it = c.c_int
    fp = c.POINTER(c.c_float)

    def fn(k, result, *args):
        func = getattr(lib, "sfizz_" + k)
        func.argtypes = args
        func.restype = result
        return func

    h = fn("create_synth", vp)()
    if not h:
        raise RuntimeError("The SFZ sampler (sfizz) could not be started.")
    try:
        B = 512
        fn("set_samples_per_block", None, vp, it)(h, B)
        fn("set_sample_rate", None, vp, c.c_float)(h, S)
        fn("set_num_voices", None, vp, it)(h, 64)
        fn("enable_freewheeling", None, vp)(h)
        fn("set_sample_quality", None, vp, it, it)(h, 1, 6)
        if not fn("load_file", c.c_bool, vp, c.c_char_p)(h, str(bank).encode("utf-8")):
            raise ValueError(f"The SFZ bank {name} could not be loaded. Check the file and its sample files.")
        if fn("get_num_regions", it, vp)(h) <= 0:
            raise ValueError(f"The SFZ bank {name} holds no playable region. Check its sample files.")
        on, off = [fn("send_note_" + n, None, vp, it, it, it) for n in ("on", "off")]
        cc = fn("send_cc", None, vp, it, it, it)
        wheel = fn("send_pitch_wheel", None, vp, it, it)
        process = fn("render_block", None, vp, c.POINTER(fp), it, it)
        ev = []
        time = 0
        for msg in mido.MidiFile(path):
            time += msg.time
            if msg.type in ("note_on", "note_off"):
                ev.append(
                    (
                        round(time * S),
                        on if msg.type == "note_on" and msg.velocity else off,
                        (msg.note, msg.velocity),
                    )
                )
            elif msg.type == "control_change":
                ev.append((round(time * S), cc, (msg.control, msg.value)))
            elif msg.type == "pitchwheel":
                ev.append((round(time * S), wheel, (msg.pitch,)))
        n = round(S * time)
        data = np.zeros((n, 2), "f")
        buf = np.zeros((2, B), "f")
        channels = (fp * 2)(*(v.ctypes.data_as(fp) for v in buf))
        j = 0
        for i in range(0, n, B):
            count = min(n - i, B)
            # an event on the very end of the file (the closing all-notes-off) goes out with the last block
            while j < len(ev) and (ev[j][0] < i + count or i + count == n):
                pos, f, values = ev[j]
                f(h, min(pos, n - 1) - i, *values)
                j += 1
            process(h, channels, 2, count)
            data[i : i + count] = buf[:, :count].T
        if j != len(ev):
            raise RuntimeError(f"The SFZ bank {name} did not get all of its notes.")
        if not np.isfinite(data).all() or abs(data).max() <= 0.0001:
            raise ValueError(f"The SFZ bank {name} made no sound for these notes. "
                             "They may lie outside its range, or its sample files are missing.")
        sf.write(wav, data, S, subtype="FLOAT")
        return data
    finally:
        fn("free", None, vp)(h)


import xml.etree.ElementTree as ET

from plugin_host import load_plugin


def vst(name, **kw):
    location = next(
        (x for x in (D / "Dragonfly").rglob("Dragonfly" + name + ".vst3") if x.is_file()), None
    )
    if location is None:
        raise RuntimeError(f"The reverb Dragonfly{name} is not installed in this Studio. Run setup.cmd again.")
    effect = load_plugin(str(location))
    for k, v in kw.items():
        if k not in effect.parameters:
            raise ValueError(f"The reverb Dragonfly{name} has no setting {k}.")
        setattr(effect, k, v)
    return effect


def session(files, path, seconds, bpm=95):
    root = ET.Element(
        "multimedia-project",
        {
            "type": "song",
            "version": "1.0",
            "creator": "LMMS",
            "creatorversion": "1.2.2",
        },
    )
    ET.SubElement(
        root,
        "head",
        bpm=str(bpm),
        mastervol="100",
        masterpitch="0",
        timesig_numerator="4",
        timesig_denominator="4",
    )
    song = ET.SubElement(root, "song")
    tc = ET.SubElement(
        song,
        "trackcontainer",
        type="song",
        visible="1",
        width="1130",
        height="730",
        x="2",
        y="5",
    )
    for name, wav in files.items():
        tr = ET.SubElement(tc, "track", name=name, type="2", muted="0", solo="0")
        s = ET.SubElement(tr, "sampletrack", vol="100", pan="0")
        ET.SubElement(s, "fxchain", enabled="0", numofeffects="0")
        ET.SubElement(
            tr,
            "sampletco",
            pos="0",
            muted="0",
            src=wav.resolve().as_posix(),
            len=str(int(np.ceil(seconds * bpm * 0.8))),
        )
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def bounce(path, wav):
    config()
    if wav.exists():
        raise FileExistsError(wav)
    cp = run_child(
        [
            lm,
            "-c",
            cfg,
            "render",
            path,
            "-f",
            "wav",
            "-a",
            "-s",
            "48000",
            "-x",
            "1",
            "-i",
            "sincbest",
            "-o",
            wav,
        ],
        cwd=lm.parent,
        env=dict(os.environ, SDL_AUDIODRIVER="dummy"),
        capture_output=True,
        timeout=170,
    )
    out = (cp.stderr + cp.stdout).decode(errors="ignore")
    print("lmms", cp.returncode, out[-130:])
    cp.check_returncode()
    z, s = sf.read(wav, always_2d=True, dtype="float32")
    if s != S or abs(z).max() <= 0.001:
        raise RuntimeError("LMMS exported silence or the wrong sample rate for this session.")
    return z
