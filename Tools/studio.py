import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from child_process import open_child
from rack import D, S, X, bounce, cfg, config, instrument, lm, midi, session, vst

parser = argparse.ArgumentParser(
    description="PawMusic • local sampler, VST3 room & LMMS bridge"
)
s = parser.add_subparsers(dest="cmd", required=True)
for name in ["open", "bounce", "play", "project", "probe"]:
    p = s.add_parser(name)
    if name in ["open", "bounce", "project"]:
        p.add_argument("project", type=Path)
    if name in ["bounce", "play"]:
        p.add_argument("output", type=Path)
    if name == "play":
        p.add_argument("sfz", type=Path)
        p.add_argument("midi", type=Path)
    if name == "project":
        p.add_argument("tracks", type=Path)
        p.add_argument("--bpm", type=int, default=95)
args = parser.parse_args()
config()
if args.cmd == "open":
    # LMMS is a GUI application: open_child only keeps a console window from appearing beside the editor.
    open_child([lm, "-c", cfg, args.project.resolve()], cwd=lm.parent)
elif args.cmd == "project":
    if args.project.exists():
        raise FileExistsError(args.project)
    paths = {f.stem: f for f in sorted(args.tracks.glob("*.wav"))}
    if len({sf.info(f).frames for f in paths.values()}) != 1 or not all(
        sf.info(f).samplerate == S and sf.info(f).channels == 2 for f in paths.values()
    ):
        raise ValueError(f"The tracks folder needs stereo {S} Hz WAV files of one length.")
    session(
        paths, args.project, max(sf.info(f).duration for f in paths.values()), args.bpm
    )
    print(args.project)
elif args.cmd == "bounce":
    if args.output.suffix.lower() != ".wav":
        raise ValueError("The output must be a .wav file.")
    x = bounce(args.project.resolve(), args.output.resolve())
    print("seconds", len(x) / S, "sample peak", abs(x).max())
elif args.cmd == "play":
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.output.suffix.lower() != ".wav":
        raise ValueError("The output must be a .wav file.")
    print(instrument(args.sfz, args.midi, args.output).shape)
else:
    import tempfile

    with tempfile.TemporaryDirectory(dir=X) as folder:
        temp = Path(folder)
        source = temp / "test.mid"
        midi(source, [(0.25, 70, 0.7, 86), (1.2, 63, 1.3, 70)], 6)
        # the rack's own bank by name: other banks may lie beside it (sample sets of the built instruments)
        bank = next((D / "Guitar").glob("SpanishClassicalGuitar*/*.sfz"))
        a = instrument(bank, source, temp / "guitar.wav")
        z = a.copy()
        files = {"Guitar": temp / "guitar.wav"}
        for name in ["RoomReverb", "HallReverb"]:
            p = vst(name, dry_level=0, late_level=50)
            b = p(a.T.copy(), S).T
            if np.std(b) <= 0.00001:
                raise RuntimeError(f"The reverb Dragonfly{name} made no sound.")
            print(name, np.std(b))
            z += b
            files[name] = temp / (name + ".wav")
            sf.write(files[name], b, S, subtype="FLOAT")
        session(files, temp / "test.mmp", 6)
        q = bounce(temp / "test.mmp", temp / "test.wav")
        err = float(abs(z - q[: len(z)]).max())
        print("48k sampler + both effects + LMMS null error", err)
        if err >= 5e-5:
            raise RuntimeError(f"The LMMS export differs from the direct render by {err}.")
