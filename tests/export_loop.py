"""A loop export ends where the loop ends, wraps what rings on and says what it cuts."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import daw
import midi_ops
import project

S = daw.S
BAR = 2 * S  # 120 BPM, 4/4


def tone(hz, lo_s, hi_s, seconds=8.0, level=0.2):
    t = np.arange(int(seconds * S)) / S
    v = (level * np.sin(2 * np.pi * hz * t) * ((t >= lo_s) & (t < hi_s))).astype(np.float32)
    return np.stack([v, v], axis=1)


def amplitude(audio, hz, lo_s, hi_s):
    piece = audio[int(lo_s * S) : int(hi_s * S), 0]
    return float(2 * abs(np.mean(piece * np.exp(-2j * np.pi * hz * np.arange(len(piece)) / S))))


class LoopTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("current_branch", "current_commit"):
            mock = patch.object(project, name, return_value="test")
            mock.start()
            self.addCleanup(mock.stop)
        self.count = 0

    def song(self, track, audio=None, notes=None, loop=None, fx=None, clips=None, core=False, bars=1):
        """A new song with one track, looping its first `bars` bars."""
        self.count += 1
        d = self.root / f"s{self.count}"
        project.init_song(d, name="Loop", bpm=120.0, bars=4)
        if audio is not None:
            sf.write(str(d / "stems" / f"{track}.wav"), audio, S, subtype="FLOAT")
            project.add_track(d, track, "stem", f"stems/{track}.wav")
        else:
            (d / "midi").mkdir(exist_ok=True)
            midi_ops.from_json({"bpm": 120, "notes": notes}, d / "midi" / f"{track}.mid")
            project.add_track(d, track, "midi", f"midi/{track}.mid", engine={"type": "synth", "name": "saw", "params": {}})
        song = project.load_song(d)
        song["master"].update(ceiling_db=None, tail_pad_s=0)
        if core:
            song["master"]["mix"] = "core"
        song["loop"].update(enabled=True, end_bar=bars, **(loop or {}))
        if fx:
            song["tracks"][track]["fx"] = fx
        if clips:
            song["tracks"][track]["clips"] = clips
        project.save_song(d, song)
        return d

    def export(self, d):
        receipt = daw.render_song(d, tag="t", encode_flac=False, measure_loudness=False, use_cache=True)
        return receipt, sf.read(receipt["master_wav"], dtype="float32", always_2d=True)[0]

    def test_a_recording_that_goes_on_is_cut_at_the_loop_end_and_said(self):
        audio = tone(1000, 0, 2) + tone(3000, 2, 4)
        for core in (False, True):
            for clips in (None, [{"start_bar": 0}]):
                d = self.song("pad", audio=audio, core=core, clips=clips)
                receipt, out = self.export(d)
                worst = amplitude(out, 3000, 0, 1.99)
                self.assertLess(worst, 0.001, f"core={core} clips={clips}: the music after the loop is in it")
                self.assertGreater(amplitude(out, 1000, 0, 1.9), 0.19)
                said = [w for w in receipt["warnings"] if "goes on past the loop end" in w]
                self.assertEqual(len(said), 1, receipt["warnings"])
                # A second export reads the stem from the cache and says it again.
                self.assertEqual(self.export(d)[0]["warnings"], receipt["warnings"])

    def test_a_loop_saved_without_the_choice_still_rings_over(self):
        audio = tone(1000, 0, 2) + tone(3000, 2, 4)
        d = self.song("pad", audio=audio)
        song = project.load_song(d)
        del song["loop"]["past_end"]
        project.save_song(d, song)
        _, old = self.export(d)
        self.assertGreater(amplitude(old, 3000, 0, 1.99), 0.19)
        song["loop"]["past_end"] = "ring"
        project.save_song(d, song)
        _, ring = self.export(d)
        self.assertEqual(float(np.abs(ring - old).max()), 0.0)

    def test_a_note_held_past_the_loop_end_ends_there(self):
        held = self.song("lead", notes=[{"beat": 2, "dur": 6, "pitch": 57, "vel": 100}])
        exact = self.song("lead", notes=[{"beat": 2, "dur": 2, "pitch": 57, "vel": 100}])
        receipt, out = self.export(held)
        _, truth = self.export(exact)
        worst = np.abs(out - truth)
        at = np.unravel_index(worst.argmax(), worst.shape)
        self.assertEqual(float(worst.max()), 0.0, f"{worst.max():.4f} at sample {at[0]}, channel {at[1]}")
        self.assertIn("Track 'lead': 1 note held past the loop end ends there.", receipt["warnings"][0])

    def test_a_note_and_a_pedal_held_on_a_new_synth_track_stop_or_ring_over_as_the_loop_says(self):
        # A new song's saw plays in the sound core. The pedal case lifts only after the loop has ended.
        down = midi_ops.ControlEvent(0.0, "control_change", 0, 0, control=64, value=127)
        up = midi_ops.ControlEvent(6.0, "control_change", 0, 0, control=64, value=0)
        cases = {"held note": ([midi_ops.Note(3, 3, 69, 100)], []), "held pedal": ([midi_ops.Note(1, 0.5, 69, 100)], [down, up])}
        for name, (notes, controls) in cases.items():
            for past_end in ("cut", "ring"):
                with self.subTest(name, past_end=past_end):
                    d = self.song("keys", notes=[{"beat": 0, "dur": 1, "pitch": 60}], loop={"past_end": past_end})
                    self.assertTrue(project.current_instrument(project.load_song(d), {"type": "synth", "name": "saw"}))
                    midi_ops.write_midi(midi_ops.MidiDocument(960, 120.0, (4, 4), notes, controls), d / "midi/keys.mid")
                    out = self.export(d)[1]
                    wrapped = amplitude(out, 440, 0.2, 0.45)
                    if past_end == "cut":
                        self.assertLess(wrapped, 0.001, "nothing held goes past the loop end")
                    else:
                        self.assertGreater(wrapped, 0.02, "what is held past the loop end comes round")

    def test_what_the_effects_ring_on_wraps_to_the_start(self):
        echo = [{"fx": "Delay", "delay_seconds": 0.75, "feedback": 0.0, "mix": 0.5}]
        d = self.song("pad", audio=tone(1000, 1.5, 2) + tone(3000, 2, 4), fx=echo)
        receipt, out = self.export(d)
        self.assertGreater(amplitude(out, 1000, 0.26, 0.74), 0.05, "the echo of the loop's last notes is gone")
        self.assertLess(amplitude(out, 3000, 0, 1.99), 0.001)

    def test_a_tail_that_is_cut_is_said(self):
        echo = [{"fx": "Delay", "delay_seconds": 1.5, "feedback": 0.9, "mix": 0.5}]
        d = self.song("pad", audio=tone(1000, 0, 2), fx=echo, loop={"tail_wrap_s": 1.0})
        receipt, _ = self.export(d)
        self.assertTrue(any("still sounds when the loop tail ends after 1 s" in w for w in receipt["warnings"]),
                        receipt["warnings"])

    def test_a_tail_longer_than_the_loop_keeps_coming_round(self):
        buf = np.zeros((10, 2), dtype=np.float32)
        buf[3:] = np.arange(1, 8, dtype=np.float32)[:, None]
        np.testing.assert_array_equal(daw._wrap_loop_buffer(buf, 0, 3, fold=True)[:, 0], [1 + 4 + 7, 2 + 5, 3 + 6])


if __name__ == "__main__":
    unittest.main()
