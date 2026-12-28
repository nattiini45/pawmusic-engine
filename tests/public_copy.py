"""A copy of the engine without the private modules renders every song that needs none of them."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
PATHS = ROOT / "mirror" / "paths.txt"
# The private repository lists what a public copy leaves out; a public copy has neither the list nor the files.
ABSENT = {
    Path(path).stem
    for verb, path in (line.split() for line in (PATHS.read_text(encoding="utf-8").splitlines() if PATHS.is_file() else []))
    if verb == "exclude" and path.startswith("Tools/") and path.count("/") == 1 and path.endswith(".py")
}


class Absent:
    def find_spec(self, name, path=None, target=None):
        if name in ABSENT:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


sys.meta_path.insert(0, Absent())
sys.path.insert(0, str(ROOT / "Tools"))
import daw
import midi_ops
import project

S = daw.S


class PublicCopyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.song = Path(tmp.name) / "Song"
        project.init_song(self.song, name="Plain", bpm=120.0, bars=2)
        take = np.full((8 * S, 2), 0.25, np.float32)
        sf.write(self.song / "stems/take.wav", take, S, subtype="FLOAT")
        notes = [midi_ops.Note(0, 1, 60, 90), midi_ops.Note(6, 12, 64, 90)]
        midi_ops.write_midi(midi_ops.MidiDocument(480, 120, (4, 4), notes, []), self.song / "midi/tune.mid")
        project.add_track(self.song, "take", "stem", "stems/take.wav")
        project.add_track(self.song, "tune", "midi", "midi/tune.mid")
        song = project.load_song(self.song)
        song.pop("loop", None)
        project.save_song(self.song, song)

    def render(self):
        return daw.render_song(self.song, encode_flac=False, measure_loudness=False, allow_truncation=True)

    def change(self, **fields):
        song = project.load_song(self.song)
        song["tracks"]["take"].update(fields)
        project.save_song(self.song, song)

    def test_a_plain_song_renders_and_changes_tempo(self):
        receipt = self.render()
        self.assertFalse(receipt.get("track_errors"), receipt.get("track_errors"))
        mix = sf.read(self.song / "renders/latest/stems/take.wav", always_2d=True)[0]
        self.assertGreater(float(np.abs(mix).max()), 0.1)
        self.assertEqual({w.split("'")[1] for w in project.set_tempo(self.song, 150)["warnings"] if "past" in w}, {"take", "tune"})

    def test_a_song_that_needs_a_private_part_says_so(self):
        if not ABSENT and (ROOT / "Tools/core_host.py").is_file():
            self.skipTest("this copy has the private parts")
        for fields, message in (
            ({"fx": [{"fx": "paw:eq"}]}, "built-in tools"),
            ({"fx": [], "clips": [{"start_bar": 0.0, "edit": 1}]}, "edited clips"),
        ):
            with self.subTest(message):
                self.change(**fields)
                with self.assertRaisesRegex((RuntimeError, ValueError), message + ", which this copy of the engine doesn't include"):
                    self.render()


if __name__ == "__main__":
    unittest.main()
