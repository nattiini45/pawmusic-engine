"""Build a natural-decay, four-take pickup bank. Run from Tools/instruments.py."""

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import bankkit as bk


def build(recipe, expected, velocities, octave, hp):
    instrument = Path(recipe).resolve().parent
    source = instrument.parents[1] / "build/Sources" / instrument.name
    lock = (instrument / "samples.json").read_bytes()
    if hashlib.sha256(lock).hexdigest() != expected:
        raise ValueError("Changed sample list; review and pin the new recipe")
    info = json.loads(lock)
    files = info.pop("files")
    for path, digest in files.items():
        if hashlib.sha256((source / Path(path).name).read_bytes()).hexdigest() != digest:
            raise ValueError(path)
    shutil.copyfile(source / "LICENSE", "NOTICE.txt")
    bank = bk.Bank(instrument.name.lower())
    seen = set()
    for path in sorted(files):
        if path == "LICENSE":
            continue
        f = source / Path(path).name
        note, dynamic, rr, *_ = f.stem.split("_")
        # The libraries name C4 differently. Use sounding pitch, not the SFZ's layout.
        key = 12 * (int(note[-1]) + octave) + bk.NOTES[note[0].upper()] - int("b" in note)
        slot = (key, velocities.index(dynamic), int(rr[-1]) - 1)
        assert slot not in seen and 0 <= slot[2] < 4
        seen.add(slot)
        y = bk.highpass(bk.read(f), hp)
        y = y[bk.onset(y, .018, 90):]
        y[:24] *= np.linspace(0, 1, 24)
        # Anchor the settled note only; do not flatten pick, fret or string movement.
        cents = bk.pitch(y, key, .18, .8)
        assert abs(cents) < 60 and len(y) > bk.S
        level = min(.092 / bk.body(y, .034, .33), .79 / np.max(abs(y)))
        bank.add(bk.fade_out(y, .09), *slot, level, cents, source=path)
    assert len(seen) == 17 * len(velocities) * 4
    bank.close(dict(**info, lock_sha256=expected, velocity=velocities, loop=False))
