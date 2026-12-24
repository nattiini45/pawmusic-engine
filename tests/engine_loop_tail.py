"""Regression tests for audio stems that cross the loop end."""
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


class LoopTailTests(SongCase):
    def test_guitar_wraps_only_tails_of_notes_before_loop_end(self):
        import numpy as np
        import soundfile as sf

        song = project.default_song("guitar", bars=2)
        song["master"].update(ceiling_db=None, tail_pad_s=0)
        song["loop"] = dict(enabled=True, start_bar=0, end_bar=1, tail_wrap_s=2)
        track = dict(id="lead", kind="midi", source="lead.json", engine=dict(type="guitar"))
        song["tracks"] = {"lead": track}

        def print_lead(notes, folder):
            self.assertTrue(notes)
            audio = np.zeros((4 * daw.S, 2), dtype="float32")
            for start, *_ in notes:
                frame = round(start * daw.S)
                audio[frame] = 1
                audio[frame + daw.S // 2 + 200] = .25
            return {"Stack": audio}

        for offset, early in ((0, True), (1, True), (0, False)):
            with self.subTest(offset=offset, early=early), patch("guitar.print_lead", print_lead):
                track["clips"] = [dict(start_bar=offset / 2)] if offset else []
                cutoff = (2 - offset) * daw.S
                frames = [cutoff, cutoff + daw.S // 2]
                if early:
                    frames.insert(0, cutoff - daw.S // 2)
                notes = [[f / daw.S, 72, .25, 100, 48, 0] for f in frames]
                (self.root / "lead.json").write_text(json.dumps(dict(notes=notes)), encoding="utf-8")
                project.save_song(self.root, song)
                receipt = self.render(use_cache=False)
                out, _ = sf.read(receipt["master_wav"])
                self.assertEqual(out[daw.S // 2, 0], 0)
                self.assertEqual(out[0, 0], 0)
                self.assertAlmostEqual(out[200, 0], .25 if early else 0, places=6)

    def test_guitar_clip_trimmed_far_into_its_job_still_sounds(self):
        import numpy as np
        import soundfile as sf

        song = project.default_song("guitar", bars=2)
        song["master"].update(ceiling_db=None, tail_pad_s=0)
        song["loop"] = dict(enabled=True, start_bar=0, end_bar=1, tail_wrap_s=2)
        song["tracks"] = {"lead": dict(id="lead", kind="midi", source="lead.json", engine=dict(type="guitar"),
                                       clips=[dict(start_bar=0, trim_start_s=5.0)])}

        def print_lead(notes, folder):
            audio = np.zeros((8 * daw.S, 2), dtype="float32")
            for start, *_ in notes:
                audio[round(start * daw.S)] = .5
            return {"Stack": audio}

        notes = [[5.2, 72, .25, 100, 48, 0]]
        (self.root / "lead.json").write_text(json.dumps(dict(notes=notes)), encoding="utf-8")
        project.save_song(self.root, song)
        with patch("guitar.print_lead", print_lead):
            out, _ = sf.read(self.render(use_cache=False)["master_wav"])
        self.assertAlmostEqual(out[round(.2 * daw.S), 0], .5, places=6)

    def test_a_guitar_clip_fades_at_its_own_end_not_at_the_loop_end(self):
        import numpy as np
        import soundfile as sf

        song = project.default_song("guitar", bars=2)
        song["master"].update(ceiling_db=None, tail_pad_s=0)
        song["loop"] = dict(enabled=True, start_bar=0, end_bar=1, tail_wrap_s=0)
        song["tracks"] = {"lead": dict(id="lead", kind="midi", source="lead.json", engine=dict(type="guitar"),
                                       clips=[dict(start_bar=0, fade_out_s=1.0)])}

        def print_lead(notes, folder):
            return {"Stack": np.full((8 * daw.S, 2), .5, dtype="float32")}

        (self.root / "lead.json").write_text(json.dumps(dict(notes=[[0.0, 72, .25, 100, 48, 0]])), encoding="utf-8")
        project.save_song(self.root, song)
        with patch("guitar.print_lead", print_lead):
            out, _ = sf.read(self.render(use_cache=False)["master_wav"])
        self.assertAlmostEqual(out[round(1.9 * daw.S), 0], .5, places=6)

    def test_audio_stem_tail_wraps_onto_loop_start(self):
        import numpy as np
        import soundfile as sf

        # 120 BPM, 4/4: one bar is 2.0 s. The loop is bar 0..1 with a 2.0 s tail.
        song = project.default_song("loop", bars=2)
        song["master"].update(ceiling_db=None, tail_pad_s=0)
        song["loop"] = dict(enabled=True, start_bar=0, end_bar=1, tail_wrap_s=2.0)
        song["tracks"].clear()
        song["tracks"]["pad"] = dict(id="pad", kind="stem", source="pad.wav")
        project.save_song(self.root, song)

        n = 4 * daw.S
        t = np.arange(n) / daw.S
        env = np.clip((3.0 - t) / 0.8, 0.0, 1.0) * (t >= 1.0)
        tone = 0.5 * np.sin(2 * np.pi * 997.25 * (t - 1.0)) * env
        stem = np.stack([tone, tone], axis=1).astype("float32")
        sf.write(self.root / "pad.wav", stem, daw.S, subtype="FLOAT")

        receipt = self.render(tag="loop", use_cache=False)
        out, _ = sf.read(receipt["master_wav"], always_2d=True, dtype="float32")
        loop_f = 2 * daw.S

        self.assertEqual(len(out), loop_f)
        np.testing.assert_allclose(out, stem[:loop_f] + stem[loop_f : 2 * loop_f], atol=1e-6)
        self.assertLess(receipt["loop_seam"]["seam_step_max_abs"], 0.01)


class LoopClipTests(SongCase):
    def test_content_starting_at_the_loop_end_is_silent(self):
        import numpy as np
        import soundfile as sf

        # The loop ends at bar 1 (2.0 s). An audio clip and a MIDI note that
        # both start exactly there must not sound, exactly as MIDI already does.
        song = project.default_song("loopclips", bars=4)
        song["master"].update(ceiling_db=None, tail_pad_s=0)
        song["loop"] = dict(enabled=True, start_bar=0, end_bar=1, tail_wrap_s=2.0)
        song["tracks"].clear()
        n = 2 * daw.S
        tone = (0.5 * np.sin(2 * np.pi * 440.0 * np.arange(n) / daw.S)).astype("float32")
        sf.write(self.root / "late.wav", np.stack([tone, tone], axis=1), daw.S, subtype="FLOAT")
        song["tracks"]["late"] = dict(id="late", kind="stem", source="late.wav", clips=[dict(start_bar=1.0)])
        doc = midi_ops.MidiDocument(960, 120, (4, 4), [midi_ops.Note(4, 1, 69, 100)], [])
        midi_ops.write_midi(doc, self.root / "late.mid")
        song["tracks"]["late_midi"] = dict(
            id="late_midi", kind="midi", source="late.mid", engine=dict(type="synth")
        )
        project.save_song(self.root, song)

        receipt = self.render(tag="loopclips", use_cache=False)
        out, _ = sf.read(receipt["master_wav"], always_2d=True, dtype="float32")
        self.assertLess(receipt["master_peak_dbfs"], -100)
        self.assertEqual(float(np.max(np.abs(out))), 0.0)


if __name__ == "__main__":
    unittest.main()
