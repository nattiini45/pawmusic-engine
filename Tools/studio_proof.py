"""Exercise the installed, checkout-local studio. No user project or optional plugins."""

import json
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf
import mido

import machines
import perform
import rack
from layout import ROOT, D, plugin
from studio_dist import VOICES

SECONDS = 4
RATE = rack.S


def signal(name, data):
    if data.shape != (SECONDS * RATE, 2) or not np.isfinite(data).all() or abs(data).max() < 1e-5:
        raise ValueError(f"Invalid signal: {name}")
    print(name, data.shape, "peak", float(abs(data).max()), flush=True)
    return data


def prove():
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=work, prefix="studio-proof-"))
    print("Studio diagnostic:", folder, flush=True)
    stems = folder / "stems"
    stems.mkdir()
    tracks = {}
    peaks = {}

    def add(name, audio, level):
        x = signal(name, audio)
        path = stems / (name + ".wav")
        sf.write(path, x * (level / abs(x).max()), RATE, subtype="FLOAT")
        tracks[name] = path

    banks = {
        "Piano": (next((D / "Piano").glob("UprightPianoKW*/*.sfz")), 64),
        "Spanish": (next((D / "Guitar").glob("SpanishClassicalGuitar*/*.sfz")), 59),
        "Electric": (next((D / "Electric").glob("EGuitarFSBS-direct*/*bridge*.sfz")), 54),
        "Cello": (D / "VSCO-CE/CelloEnsSusVib.sfz", 50),
        "Ixox": (ROOT / "build/Sources/Ixox/Ixox Flute.sfz", 72),
    }
    dry = {}
    for i, (name, (bank, key)) in enumerate(banks.items()):
        score = folder / (name + ".mid")
        rack.midi(score, [(.12 + i * .35, key, .55, 85)], SECONDS)
        x = rack.instrument(bank, score, folder / (name + ".wav"))
        dry[name] = signal(name, x)
        peaks[name] = float(abs(x).max())
    add("Keys", dry["Piano"], .14)
    add("Strings", dry["Cello"], .09)
    notes = dict(Axle=35, Breaker=60, Cedar=59, Copper=58, Lark=72, Maple=61, Pipit=67, Walnut=35, Willow=70)
    for name in VOICES:
        if perform.where(name) != plugin(name, None):
            raise ValueError("Wrong instrument: " + name)
        channel = 5 if name == "Cedar" else 0
        start = 1.15 if name == "Breaker" else .55
        events = [mido.Message(kind, note=notes[name], velocity=v, time=t, channel=channel)
                  for kind, v, t in [("note_on", 91, start), ("note_off", 0, start + .65)]]
        x = signal(name, perform.play(name, events, SECONDS))
        peaks[name] = float(abs(x).max())
        if name in ("Breaker", "Axle"):
            effect = "Amber" if name == "Breaker" else "Speaker"
            processed = machines.pickup(x.mean(axis=1), effect)
            add(effect, np.column_stack((processed, processed)), .13)
    for name, send in [("RoomReverb", "Spanish"), ("HallReverb", "Piano")]:
        wet = rack.vst(name, dry_level=0, late_level=50)(dry[send].T.copy(), RATE).T
        if np.max(abs(wet[int(1.25 * RATE):])) < 1e-6:
            raise ValueError("No tail: " + name)
        add(name, wet, .035)
    mmp = folder / "studio.mmp"
    rack.session(tracks, mmp, SECONDS, bpm=100)
    mix = rack.bounce(mmp, folder / "bounce.wav")
    layers = {k: sf.read(v, always_2d=True)[0] for k, v in tracks.items()}
    target = np.sum(list(layers.values()), axis=0)
    if mix.shape[1] != 2 or len(mix) < len(target) or not np.isfinite(mix).all():
        raise ValueError("Bad LMMS bounce")
    delta = mix[:len(target)] - target
    error = float(max(abs(delta).max(), abs(mix[len(target):]).max(initial=0)))
    omitted = float(abs(delta + layers["Amber"]).max())
    if error > 5e-5 or omitted < .01:
        raise ValueError(f"Failed session recall {error}, missing-track control {omitted}")
    # Diagnostic peak gain and limiter only. This is not a musical loudness target.
    # The limiter can add makeup gain up to full scale. Keep headroom on both sides.
    from classic_fx import Limiter

    guarded = Limiter(threshold_db=-2, release_ms=90)((mix * (.50 / abs(mix).max())).T.copy(), RATE).T
    if not np.isfinite(guarded).all() or not .01 < abs(guarded).max() < 1:
        raise ValueError("Invalid pre-export limiter output")
    guarded *= .80 / abs(guarded).max()
    master = folder / "master.flac"
    sf.write(master, guarded, RATE, subtype="PCM_24")
    final, rate = sf.read(master, always_2d=True)
    if (rate != RATE or sf.info(master).subtype != "PCM_24" or final.shape != mix.shape
            or not np.isfinite(final).all() or not .01 < abs(final).max() < 1
            or abs(final - guarded).max() > 2e-7):
        raise ValueError("Bad FLAC round trip")
    receipt = dict(rate=rate, voices=peaks, tracks=list(tracks), max_error=error, omitted_error=omitted,
                   master_frames=len(final), master_peak=float(abs(final).max()))
    (folder / "proof.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("PASS: studio signal path", receipt, flush=True)
