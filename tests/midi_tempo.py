"""A MIDI file with tempo changes says they are not played, wherever it is added, checked or exported."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mido

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import daw
import midi_ops
import project

TPB = 480


def write(path, tempos, signature=(4, 4)):
    """A file with one note per beat over four bars; `tempos` is [(beat, bpm)]."""
    mid = mido.MidiFile(ticks_per_beat=TPB)
    meta, notes = mido.MidiTrack(), mido.MidiTrack()
    mid.tracks += [meta, notes]
    meta.append(mido.MetaMessage("time_signature", numerator=signature[0], denominator=signature[1], time=0))
    at = 0
    for beat, bpm in tempos:
        tick = int(beat * TPB)
        meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=tick - at))
        at = tick
    for _ in range(16):
        notes.append(mido.Message("note_on", note=60, velocity=90, time=0))
        notes.append(mido.Message("note_off", note=60, velocity=0, time=TPB))
    mid.save(str(path))
    return path


class TempoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("current_branch", "current_commit"):
            mock = patch.object(project, name, return_value="test")
            mock.start()
            self.addCleanup(mock.stop)

    def says(self, found, bar=3):
        self.assertEqual(len(found), 1, found)
        self.assertIn("120 to 60 bpm", found[0])
        self.assertIn(f"bar {bar}", found[0])
        self.assertIn("not played", found[0])

    def test_inspect_and_validate(self):
        path = write(self.root / "slows.mid", [(0, 120), (8, 60)])
        self.says(midi_ops.inspect_midi(path).get("warnings", []))
        checked = midi_ops.validate_midi(path)
        self.says(checked.get("warnings", []))
        self.assertTrue(checked["valid"])

    def test_bar_follows_the_meter(self):
        path = write(self.root / "three.mid", [(0, 120), (9, 60)], signature=(3, 4))
        self.says(midi_ops.inspect_midi(path).get("warnings", []), bar=4)

    def test_a_change_from_the_default_tempo_counts(self):
        path = write(self.root / "late.mid", [(8, 60)])
        self.says(midi_ops.inspect_midi(path).get("warnings", []))

    def test_one_tempo_says_nothing(self):
        for name, tempos in (("plain", []), ("fast", [(0, 93)]), ("again", [(0, 93), (8, 93)]), ("replaced", [(0, 60), (0, 93)])):
            path = write(self.root / f"{name}.mid", tempos)
            self.assertNotIn("warnings", midi_ops.inspect_midi(path), name)
            self.assertNotIn("warnings", midi_ops.validate_midi(path), name)

    def test_from_json_command(self):
        payload = self.root / "in.json"
        payload.write_text(json.dumps({"bpm": 120, "tempo_map": [[8, 60]], "notes": [[0, 60, 1, 90], [9, 60, 1, 90]]}), encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", ["midi_ops.py", "from-json", str(payload), str(self.root / "out.mid")]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(midi_ops.main(), 0)
        self.says([line for line in err.getvalue().splitlines() if line])
        self.assertEqual(out.getvalue().strip(), str(self.root / "out.mid"))

    def test_add_and_export(self):
        d = self.root / "song"
        project.init_song(d, name="Slows", bpm=120.0, bars=4)
        write(d / "midi" / "lead.mid", [(0, 120), (8, 60)])
        write(d / "midi" / "pad.mid", [(0, 93)])
        added = project.add_track(d, "lead", "midi", "midi/lead.mid")
        self.says(added.get("warnings", []))
        self.assertNotIn("warnings", project.add_track(d, "pad", "midi", "midi/pad.mid"))
        self.assertNotIn("warnings", project.load_song(d)["tracks"]["lead"])
        for tag in ("first", "again"):
            receipt = daw.render_song(d, tag=tag, encode_flac=False)
            found = [w for w in receipt["warnings"] if "bpm" in w]
            self.says(found)
            self.assertIn("Track 'lead'", found[0])
        for command, name in (("export-mmp", "slows.mmp"), ("export-dawproject", "slows.dawproject")):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(daw.main([command, str(d), str(self.root / name), "--tag", "again"]), 0)
            self.says([line for line in err.getvalue().splitlines() if "bpm" in line])
            self.assertEqual(out.getvalue().strip(), str(self.root / name))


if __name__ == "__main__":
    unittest.main()
