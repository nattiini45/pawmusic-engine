"""Regression tests for MIDI program changes reaching hosted instruments."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import daw
import midi_ops
import project


class SongCase(unittest.TestCase):
    """A throwaway song outside every repository, with git receipts stubbed."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        policy = patch.dict(os.environ, {"PAWMUSIC_TRUSTED_PLUGIN_DIRS": json.dumps([tmp.name])})
        policy.start()
        self.addCleanup(policy.stop)
        for name in ("current_branch", "current_commit"):
            mock = patch.object(project, name, return_value="test")
            mock.start()
            self.addCleanup(mock.stop)

    def render(self, **kw):
        return daw.render_song(self.root, **dict(dict(encode_flac=False, measure_loudness=False), **kw))


class ProgramChangeTests(SongCase):
    def setUp(self):
        super().setUp()
        doc = midi_ops.MidiDocument(
            960, 120, (4, 4),
            [midi_ops.Note(0, 1, 69, 100)],
            [midi_ops.ControlEvent(0, "program_change", 0, program=42)],
        )
        midi_ops.write_midi(doc, self.root / "b.mid")
        import soundfile as sf
        import numpy as np
        sf.write(self.root / "a.wav", np.zeros(daw.S, dtype="float32"), daw.S)

    def test_seconds_messages_keep_program_change(self):
        doc = midi_ops.read_midi(self.root / "b.mid")
        msgs = daw._midi_doc_to_seconds_messages(doc, 120.0)
        programs = [m for m in msgs if m.type == "program_change"]
        self.assertEqual([(m.channel, m.program) for m in programs], [(0, 42)])

    def test_both_render_paths_carry_program_change(self):
        import mido
        import numpy as np
        import rack

        song = project.default_song("patch", bars=2)
        song["master"].update(ceiling_db=None, tail_pad_s=0)
        song["tracks"].clear()
        bank = self.root / "bank.sfz"
        bank.write_text("<region> key=69 ampeg_release=0.05 sample=a.wav\n", encoding="utf-8")
        fake_vst = self.root / "fake.vst3"
        fake_vst.write_bytes(b"fixture")
        song["tracks"]["hosted"] = dict(
            id="hosted", kind="midi", source="b.mid", engine=dict(type="vst3", path=str(fake_vst))
        )
        song["tracks"]["sampled"] = dict(
            id="sampled", kind="midi", source="b.mid", engine=dict(type="sfz", path=str(bank))
        )
        project.save_song(self.root, song)

        seen: dict[str, list] = {}

        def load_plugin(path):
            def plugin(msgs, **kwargs):
                seen["vst3"] = list(msgs)
                return np.zeros((2, int(round(kwargs["duration"] * daw.S))), dtype="float32")

            return plugin

        def instrument(bank_path, mid_path, out_wav):
            seen["sfz"] = list(mido.MidiFile(mid_path).tracks[0])
            return np.zeros((round(mido.MidiFile(mid_path).length * daw.S), 2), dtype="float32")

        with patch.object(daw.plugin_host, "load_plugin", load_plugin), patch.object(rack, "instrument", instrument):
            self.render(use_cache=False)

        self.assertIn("program_change", [m.type for m in seen["vst3"]])
        self.assertEqual([m.program for m in seen["vst3"] if m.type == "program_change"], [42])
        self.assertIn("program_change", [m.type for m in seen["sfz"]])


if __name__ == "__main__":
    unittest.main()
