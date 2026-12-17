"""Regression tests for publication, metering, caching and track isolation."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import mido
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import daw
import midi_ops
import project


class RenderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.song = project.default_song("test", bars=2)
        self.song["master"].update(ceiling_db=None, tail_pad_s=0)
        self.tracks = self.song["tracks"]
        self.tone = .9 * np.sin(np.arange(daw.S) * 2 * np.pi * 440 / daw.S)
        sf.write(self.root / "a.wav", self.tone, daw.S)
        self.tracks["a"] = dict(id="a", kind="stem", source="a.wav")
        for name in ("current_branch", "current_commit"):
            mock = patch.object(project, name, return_value="test")
            mock.start()
            self.addCleanup(mock.stop)

    def render(self, **kw):
        project.save_song(self.root, self.song)
        return daw.render_song(self.root, **dict(dict(encode_flac=False, measure_loudness=False), **kw))

    def midi(self, beat=0, **engine):
        doc = midi_ops.MidiDocument(960, 120, (4, 4), [midi_ops.Note(beat, 1, 69, 100)], [])
        midi_ops.write_midi(doc, self.root / "b.mid")
        self.tracks["b"] = dict(id="b", kind="midi", source="b.mid", engine=engine or dict(type="synth"))

    def test_silence(self):
        self.tracks.clear()
        self.song["master"].update(normalize=True, loudness_target_lufs=-14)
        r = self.render(measure_loudness=True)
        self.assertEqual(r["master"]["normalize_gain_db"], 0)
        json.dumps(r, allow_nan=False)
        json.dumps(daw.render_master_candidates(self.root, strategies=[]), allow_nan=False)

    def test_short(self):
        self.song["master"].update(normalize=True, loudness_target_lufs=-14)
        r = self.render(end_bar=.06)
        self.assertEqual(r["master"]["normalize_gain_db"], 0)
        x = sf.read(r["master_wav"])[0]
        self.assertEqual(daw.apply_reference_match(x, x, ["spectrum"], .5).shape, x.shape)

    def test_publication(self):
        r = self.render(encode_flac=True)
        directory = Path(r["master_wav"]).parent
        def snapshot():
            return {p: project.file_sha256(p) for p in directory.rglob("*") if p.is_file()}
        before = snapshot()
        self.tracks["a"]["gain_db"] = -10
        with patch.object(daw, "_measure_loudness", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            self.render(measure_loudness=True)
        self.assertEqual(before, snapshot())
        with patch.object(daw, "_encode_flac_24", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            self.render(encode_flac=True)
        self.assertEqual(before, snapshot())
        replace = os.replace
        def locked_receipt(src, dst):
            if Path(dst) == directory / "render_receipt.json":
                raise PermissionError("locked receipt")
            return replace(src, dst)
        with patch.object(os, "replace", locked_receipt), self.assertRaises(PermissionError):
            self.render()
        self.assertEqual(before, snapshot())

    def test_peaks(self):
        self.song["master"].update(ceiling_db=-12, reference=dict(path="a.wav", amount=1, match=["peak"]))
        self.assertLessEqual(self.render()["master_peak_dbfs"], -12)
        self.song["master"].update(ceiling_db=None, reference=None, gain_db=12)
        r = self.render(encode_flac=True)
        np.testing.assert_allclose(sf.read(r["master_wav"])[0], sf.read(r["master_flac"])[0], atol=2e-7)

    def test_tp_disabled(self):
        self.song["master"].update(normalize=True, loudness_target_lufs=-4, true_peak_ceiling_dbtp=None)
        with patch.object(daw.compare, "loudness", return_value={"lufs": -14, "true_peak": 10}):
            self.assertGreater(self.render()["master_peak_dbfs"], 0)

    def test_buffered(self):
        with self.assertRaisesRegex(ValueError, "automation"):
            daw._apply_fx_stages_automated(np.ones((5000, 2), "f"), [daw.pedalboard.MP3Compressor()],
                                           [dict(stage=0, param="vbr_quality", points=[[0, 3]])], 2)

    def test_send(self):
        self.song["returns"] = {"room": {"chain": []}}
        self.tracks["a"]["automation"] = {"sends": {"room": [[0, -6]]}}
        self.assertIn("room", self.render()["return_stats"])

    def test_loop(self):
        self.tracks.clear()
        self.midi(12.25)
        self.song.update(bars=4, loop=dict(enabled=True, start_bar=2, end_bar=3, tail_wrap_s=1))
        self.assertLess(self.render()["master_peak_dbfs"], -100)
        r = self.render(start_bar=2, end_bar=2.5)
        self.assertEqual((r["frames"], r["range"]["start_frame"]), (48000, 192000))

    def test_meter(self):
        self.tracks["a"]["clips"] = [{"start_bar": 1}]
        self.song.update(bars=3)
        self.render()
        self.song.update(bars=4, time_signature=[3, 4])
        self.assertEqual(self.render()["cached_tracks"], [])

    def test_wheel(self):
        doc = midi_ops.MidiDocument(960, 120, (4, 4), [midi_ops.Note(0, 2, 69, 100)],
                                    [midi_ops.ControlEvent(3, "pitchwheel", 0, pitch=8191)])
        y = daw.render_builtin_synth(doc, 120, 48000, synth_name="sine")
        self.assertEqual(np.argmax(abs(np.fft.rfft(y[:, 0]))), 440)

    def test_sfz(self):
        bank = self.root / "bank.sfz"
        bank.write_text("<region> key=69 ampeg_release=0.35 sample=a.wav\n", encoding="utf-8")
        self.tracks.clear()
        self.midi(type="sfz", path=str(bank))
        mid = mido.MidiFile(self.root / "b.mid")
        mid.tracks[0][-1].time = 960
        mid.save(self.root / "b.mid")
        import rack
        def instrument(bank, path, wav):
            return np.ones((round(mido.MidiFile(path).length * daw.S), 2), "f")
        with patch.object(rack, "instrument", instrument):
            x = sf.read(self.render()["master_wav"])[0]
            self.assertGreater(x[30000, 0], 0)
            bank.write_text("<region> key=69 volume=-12 sample=a.wav\n", encoding="utf-8")
            self.assertEqual(self.render()["cached_tracks"], [])
            sf.write(self.root / "a.wav", self.tone * .5, daw.S)
            self.assertEqual(self.render()["cached_tracks"], [])

    def test_stale(self):
        self.midi()
        self.render()
        self.midi(1)
        with self.assertRaisesRegex(ValueError, "stale"):
            daw._export_files(self.root, "latest")

    def test_rank(self):
        self.render()
        daw.render_master_candidates(self.root, strategies=[dict(master=dict(gain_db=-3))])
        self.render(tag="studio-c1")
        with self.assertRaises(FileNotFoundError):
            daw.load_master_candidates(self.root)

    def test_collision(self):
        self.tracks["A"] = dict(self.tracks["a"], id="A")
        with self.assertRaises(ValueError):
            self.render()

    def test_host(self):
        self.midi(type="vst3")
        r = self.render(vst_host_mode="process")
        self.assertTrue(r["partial"])
        self.assertEqual(set(r["raw_files"]), {"a"})
        self.assertIn("b", r["track_errors"])
        with self.assertRaises(ValueError):
            self.render(vst_host_mode="process", final=True)
        with self.assertRaises(ValueError):
            daw._export_files(self.root, "latest")
        self.midi(type="vst3", path="test.vst3")
        (self.root / "pedalboard.py").write_text(
            "import numpy as np\ndef load_plugin(*a):\n return lambda *a, **k: np.full((2,96000),np.nan,dtype='f')\n",
            encoding="utf-8")
        with patch.dict(os.environ, {"PYTHONPATH": str(self.root)}):
            r = self.render(vst_host_mode="process")
        self.assertIn("finite", r["track_errors"]["b"])


if __name__ == "__main__":
    unittest.main()
