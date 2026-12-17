"""Offline regressions for the producer desk, sample import, DSP and reload checks.
No external libraries of samples, VST host, DAW or network required.
"""

import hashlib
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest
from unittest.mock import patch

import mido
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
import midi_ops  # ty: ignore[import-not-found]  # Tools on sys.path above
import sources  # ty: ignore[import-not-found]
from machines import pickup, splice  # ty: ignore[import-not-found]

PAW = ROOT / "Tools/paw.py"
SKILLS = ROOT / "skills"


def command(*args, ok=True):
    p = sp.run([sys.executable, "-B", *args], capture_output=True, timeout=90, encoding="utf-8", errors="replace")
    if (p.returncode == 0) != ok:
        raise AssertionError((p.returncode, p.stdout[-500:], p.stderr[-500:]))
    return p.stdout


class Producer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()

    def test_desk(self):
        templates = SKILLS / "audio-lifecycle/templates"
        history = self.base / "ledger"
        add = (PAW, "desk", "record", history)
        command(*add, templates / "feedback.json", ok=False)
        command(*add, templates / "take.json")
        command(*add, templates / "take.json", ok=False)
        data = json.loads((templates / "feedback.json").read_text(encoding="utf-8"))
        bad = self.base / "bad.json"
        bad.write_text(json.dumps(dict(data, song="unrelated")), encoding="utf-8")
        command(*add, bad, ok=False)
        command(*add, templates / "feedback.json")
        report = json.loads(command(PAW, "desk", "brief", history, "--song", data["song"]))
        self.assertEqual(report[0]["feedback"], [data])
        self.assertEqual(report[0]["take"]["id"], data["parent"])
        command(PAW, "desk", "brief", ROOT, ok=False)

    def test_locks(self):
        metadata = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
        for instrument, source, size in [("Axle", "Swagbass", 205), ("Breaker", "Shinyguitar", 273),
                                         ("Ixox", "IxoxFlute", 161)]:
            info = metadata[source]
            path = ROOT / info["lock"]
            lock = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual((lock["commit"], lock["licence"]), (info["commit"], info["licence"]))
            self.assertEqual(path, sources.LOCKS[instrument])
            self.assertEqual(len(lock["files"]), size)
            if instrument != "Ixox":
                bank = (path.parent / "bank.py").read_text(encoding="utf-8")
                for dependency in (path, ROOT / "plugins/common/pickup_bank.py"):
                    self.assertIn(hashlib.sha256(dependency.read_bytes()).hexdigest(), bank)

    def test_staging(self):
        raw = self.base / "raw"
        (raw / "notes").mkdir(parents=True)
        lock = self.base / "lock.json"
        sample = raw / "notes/n.wav"
        entries = {"LICENSE": b"test\n", "notes/n.wav": b"ab\r\ncd"}
        hashes = {p: hashlib.sha256(b).hexdigest() for p, b in entries.items()}
        lock.write_text(json.dumps({"files": hashes}), encoding="utf-8")
        (raw / "LICENSE").write_bytes(b"test\r\n")
        sample.write_bytes(b"corrupt")
        with patch.object(sources, "ROOT", self.base), patch.dict(sources.LOCKS, Axle=lock):
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                sources.stage("Axle", raw)
            self.assertFalse((self.base / "build/Sources/Axle").exists())
            sample.write_bytes(entries["notes/n.wav"])
            (raw / "extra.txt").write_bytes(b"unlocked")
            dest = sources.stage("Axle", raw)
            self.assertEqual(sorted(p.name for p in dest.iterdir()), ["LICENSE", "n.wav"])
            self.assertEqual((dest / "n.wav").read_bytes(), entries["notes/n.wav"])
            with self.assertRaises(FileExistsError):
                sources.stage("Axle", raw)
            for path in ("../escape", "/abs", "x:stream", "a/../../b"):
                with self.assertRaises(ValueError):
                    sources.checked_path(raw, path)

    def test_ranges(self):
        path = self.base / "line.mid"
        for player, lo, hi in [("Breaker", 37, 84), ("Axle", 21, 69), ("Lark", 60, 96), ("Pipit", 60, 96)]:
            for key, valid in ((lo - 1, False), (lo, True), (hi, True), (hi + 1, False)):
                midi = mido.MidiFile()
                t = midi.add_track()
                t.append(mido.Message("note_on", note=key, velocity=92))
                t.append(mido.Message("note_off", note=key, time=240))
                midi.save(path)
                self.assertEqual(midi_ops.validate_midi(path, player)["valid"], valid, (player, key))

    def test_machines(self):
        x = .1 * np.sin(2 * np.pi * 440 * np.arange(24000) / 48000)
        paths = [pickup(x, name) for name in ("Amber", "Heat", "Speaker")]
        for y in paths:
            self.assertEqual(x.shape, y.shape)
            self.assertTrue(np.isfinite(y).all() and np.max(np.abs(y)) > .001)
        self.assertFalse(np.allclose(paths[0], paths[1]))
        note = mido.Message("note_on", note=69, time=.1)
        with self.assertRaises(ValueError):
            splice(x[:5000], [note])
        with self.assertRaises(ValueError):
            splice(x * 0, [note])
        y = splice(x, [note])
        self.assertTrue(np.all(y[:4800] == 0) and np.all(y[-1000:] == 0))
        self.assertGreater(np.max(np.abs(y)), .001)
        self.assertFalse(np.array_equal(y, splice(x, [mido.Message("control_change", control=74, value=0), note])))

    def test_reload(self):
        folder = self.base / "stems"
        folder.mkdir()
        src = folder / "voice.wav"
        bounce = self.base / "mix.wav"
        script = SKILLS / "instrumental-cue/scripts/session_reload_check.py"
        check = (script, "--tracks", folder, "--bounce", bounce)
        x = np.zeros((4096, 2))
        x[1000:2500] = .125
        sf.write(src, x, 48000)
        sf.write(bounce, x[:-1], 48000)
        command(*check, ok=False)
        sf.write(bounce, x, 44100)
        command(*check, ok=False)
        sf.write(bounce, np.vstack((x, x[1200])), 48000)
        self.assertFalse(json.loads(command(*check, ok=False))["passed"])
        sf.write(bounce, x * .5, 48000)
        self.assertFalse(json.loads(command(*check, ok=False))["passed"])
        sf.write(bounce, np.pad(x, ((0, 256), (0, 0))), 48000)
        receipt = self.base / "receipt.json"
        self.assertTrue(json.loads(command(*check, "--out", receipt))["passed"])
        command(*check, "--out", receipt, ok=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
