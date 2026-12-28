"""An unchanged export leaves its files alone, and a stopped one leaves nothing behind."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

TOOLS = Path(__file__).resolve().parents[1] / "Tools"
sys.path.insert(0, str(TOOLS))
import daw
import project
import publication

S = daw.S

# A render that dies while its files are staged, as a cancelled job does.
STOPPED = """
import os, sys
sys.path.insert(0, sys.argv[1])
import daw, project
project.current_branch = project.current_commit = lambda *a, **k: "test"
daw._encode_flac_24 = lambda *a, **k: os._exit(9)
daw.render_song(sys.argv[2], tag="mix")
"""


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "song"
        for name in ("current_branch", "current_commit"):
            mock = patch.object(project, name, return_value="test")
            mock.start()
            self.addCleanup(mock.stop)
        project.init_song(self.root, name="Again", bpm=120.0, bars=2)
        t = np.arange(4 * S) / S
        for name, hz in (("one", 220.0), ("two", 330.0)):
            v = (0.2 * np.sin(2 * np.pi * hz * t)).astype(np.float32)
            sf.write(str(self.root / "stems" / f"{name}.wav"), np.stack([v, v], axis=1), S, subtype="FLOAT")
            project.add_track(self.root, name, "stem", f"stems/{name}.wav", sends={"room": -18.0})
        self.folder = self.root / "renders" / "mix"

    def render(self):
        return daw.render_song(self.root, tag="mix", measure_loudness=False)

    def outputs(self):
        return {p.relative_to(self.folder).as_posix(): p for p in self.folder.rglob("*")
                if p.suffix in (".wav", ".flac")}

    def written(self):
        return {name: (p.stat().st_ino, p.stat().st_mtime_ns) for name, p in self.outputs().items()}

    def contents(self):
        return {name: p.read_bytes() for name, p in self.outputs().items()}

    def test_an_unchanged_export_writes_no_audio_again(self):
        first = self.render()
        before, data = self.written(), self.contents()
        self.assertIn("master.flac", before)
        second = self.render()
        self.assertEqual(self.written(), before)
        self.assertEqual(self.contents(), data)
        self.assertEqual(second["files"], first["files"])
        self.assertEqual(json.loads((self.folder / "render_receipt.json").read_text(encoding="utf-8"))["files"], second["files"])

    def test_one_changed_track_writes_what_it_changes(self):
        self.render()
        before = self.written()
        project.update_track(self.root, "one", gain_db=-3.0)
        self.render()
        after = self.written()
        changed = {name for name in after if after[name] != before[name]}
        self.assertIn("stems/one.wav", changed)
        self.assertIn("master.wav", changed)
        self.assertIn("master.flac", changed)
        self.assertNotIn("stems/two.wav", changed)
        data = self.contents()
        shared = self.root / "renders" / "fresh"
        daw.render_song(self.root, tag="fresh", measure_loudness=False)
        self.assertEqual(data, {name: (shared / name).read_bytes() for name in data})

    def test_a_damaged_or_missing_output_is_written_again(self):
        self.render()
        data = self.contents()
        stem = self.folder / "stems" / "one.wav"
        damaged = bytearray(stem.read_bytes())
        damaged[len(damaged) // 2] ^= 0x40
        stem.write_bytes(bytes(damaged))
        (self.folder / "stems" / "two.wav").unlink()
        self.render()
        self.assertEqual(self.contents(), data)

    def test_a_file_that_changes_before_publication_is_written_after_all(self):
        self.render()
        data = self.contents()
        real = publication.publish

        def meddle(folder, **kwargs):
            (folder / "stems" / "one.wav").write_bytes(b"something else got here first")
            return real(folder, **kwargs)

        with patch.object(publication, "publish", meddle):
            receipt = self.render()
        self.assertEqual(self.contents(), data)
        self.assertEqual(json.loads((self.folder / "render_receipt.json").read_text(encoding="utf-8"))["files"], receipt["files"])

    def test_a_stopped_export_leaves_nothing_behind(self):
        self.render()
        whole = self.contents()
        project.update_track(self.root, "one", gain_db=-3.0)
        done = subprocess.run([sys.executable, "-B", "-c", STOPPED, str(TOOLS), str(self.root)])
        self.assertEqual(done.returncode, 9)
        renders = self.root / "renders"
        self.assertTrue(list(renders.glob(".render-*")), "the stopped export staged nothing")
        self.assertEqual(self.contents(), whole, "a stopped export touched the finished set")
        self.render()
        self.assertEqual(list(renders.glob(".render-*")), [])
        self.assertEqual(list(renders.rglob("*.tmp*")), [])


if __name__ == "__main__":
    unittest.main()
