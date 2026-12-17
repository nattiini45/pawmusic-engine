"""Opt-in real player -> study machine -> LMMS -> decoded null test.

Uses a short technical note pair, never a project. No download or installation.
Requires four probed builds, the rack, and optionally Cedar and Ixox.
"""

import argparse
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile

import mido
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
PAW = ROOT / "Tools/paw.py"
STUDIO = ROOT / "Tools/studio.py"
CHECK = ROOT / "skills/instrumental-cue/scripts/session_reload_check.py"


def run(*args):
    sp.run([sys.executable, "-B", *args], cwd=ROOT, timeout=180, check=True)


def notes(path, keys, channel=0):
    midi = mido.MidiFile(ticks_per_beat=480)
    t = midi.add_track()
    for key in keys:
        t.append(mido.Message("note_on", note=key, channel=channel, velocity=91, time=80))
        t.append(mido.Message("note_off", note=key, channel=channel, time=400))
    t.append(mido.MetaMessage("end_of_track", time=960))
    midi.save(path)


def check(path):
    x, rate = sf.read(path, always_2d=True)
    if rate != 48000 or x.shape != (96000, 2) or not np.isfinite(x).all() or not .0001 < np.max(abs(x)) < 1:
        raise ValueError(f"Invalid signal: {path.name} {rate} {x.shape} {np.max(abs(x))}")
    print(path.name, rate, x.shape, float(np.max(abs(x))), flush=True)
    return x


def verify(folder, args):
    folder = folder.resolve()
    tracks = folder / "stems"
    tracks.mkdir()
    players = {
        "Pipit": ([67, 69], ["Finch", "SplitCane"]),
        "Breaker": ([60, 62], ["BreakerDI"]),
        "Axle": ([35, 37], ["AxleDI"]),
        "Lark": ([72, 74], ["Skylark", "Linnet", "Wren"]),
    }
    if args.cedar:
        players["Cedar"] = ([59, 61], ["CedarStudy1A", "CedarStudy1B", "CedarStudy2A", "CedarStudy2B"])
    for player, (keys, presets) in players.items():
        score = folder / (player + ".mid")
        notes(score, keys, 5 if player == "Cedar" else 0)
        seen = []
        for preset in presets:
            output = folder / (preset + ".wav")
            run(PAW, "perform", "play", player, score, output, "--preset", preset)
            x = check(output)
            if any(np.array_equal(x, old) for old in seen):
                raise ValueError(f"No audible-path difference for {preset}")
            seen.append(x)
    if args.ixox:
        run(PAW, "sources", "check", "Ixox")
        sfz = ROOT / "build/Sources/Ixox/Ixox Flute.sfz"
        run(STUDIO, "play", folder / "Ixox.wav", sfz, folder / "Lark.mid")
        check(folder / "Ixox.wav")
    for name in ("Amber", "Heat", "Speaker", "Splice"):
        source = folder / ("AxleDI.wav" if name == "Speaker" else "BreakerDI.wav")
        # A DI is an alignment/control fixture here, not a keyboard timbre recommendation.
        options = ["--contacts", folder / "Breaker.mid"] if name == "Splice" else []
        output = (folder if name == "Heat" else tracks) / (name + ".wav")
        run(PAW, "machines", name, source, output, *options)
        check(output)
    session, bounce = folder / "session.mmp", folder / "bounce.wav"
    run(STUDIO, "project", session, tracks)
    run(STUDIO, "bounce", session, bounce)
    receipt = folder / "reload.json"
    run(CHECK, "--tracks", tracks, "--bounce", bounce, "--out", receipt, "--edge", "256")
    result = json.loads(receipt.read_text(encoding="utf-8"))
    if not result["passed"] or len(result["stem_files"]) != 3:
        raise ValueError("Bad reload receipt")
    print("PASS: diagnostic signals and session recall; not a listening verdict")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cedar", action="store_true", help="also play all four Cedar studies")
    parser.add_argument("--ixox", action="store_true", help="also exercise the optional staged SFZ")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp), args)
