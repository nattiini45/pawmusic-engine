"""Regression tests for publication, metering, caching and track isolation."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import tracemalloc
import unittest
from unittest.mock import patch

import mido
import numpy as np
from scipy import signal
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import daw
import midi_ops
import project
from engine_beat_clips import BeatClipTests, TempoMapTests


class RenderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        policy = patch.dict(os.environ, {"PAWMUSIC_TRUSTED_PLUGIN_DIRS": json.dumps([tmp.name])})
        policy.start()
        self.addCleanup(policy.stop)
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

    def test_stems_overlap_flac_but_the_receipt_waits_for_both(self):
        started = threading.Event()
        writing = threading.Event()
        wav = daw._write_wav_atomic
        def encode(source, path):
            self.assertTrue(source.is_file())
            started.set()
            self.assertTrue(writing.wait(2))
            path.write_bytes(b"finished")
        def write(path, *args, **kw):
            if path.parent.name == "stems":
                writing.set()
                self.assertTrue(started.wait(2), "FLAC did not start during the stem writes")
            return wav(path, *args, **kw)
        with patch.object(daw, "_render_workers", return_value=2, create=True), \
             patch.object(daw, "_write_wav_atomic", side_effect=write), \
             patch.object(daw, "_encode_flac_24", side_effect=encode):
            r = self.render(encode_flac=True)
        self.assertEqual(Path(r["master_flac"]).read_bytes(), b"finished")
        self.assertTrue((Path(r["master_wav"]).parent / "stems/a.wav").is_file())

    def test_loudness_is_reused_only_for_unchanged_samples(self):
        self.song["master"].update(normalize=True, loudness_target_lufs=-14, true_peak_ceiling_dbtp=None)
        reading = {"lufs": -14, "lra": 3, "true_peak": -1, "max_momentary": -11}
        with patch.object(daw.compare, "loudness", return_value=reading) as meter:
            receipt = self.render(measure_loudness=True, use_cache=False)
            self.assertEqual(receipt["loudness"]["max_momentary"], -11)
            self.assertEqual(meter.call_count, 1)
            self.song["master"]["loudness_target_lufs"] = -18
            meter.reset_mock()
            self.render(measure_loudness=True, use_cache=False)
            self.assertEqual(meter.call_count, 2)

    def test_true_peak_workers_keep_the_samples_across_block_edges(self):
        n = daw._TP_BLOCK
        x = np.zeros((n * 3 + 9, 2), dtype=np.float32)
        for i in range(4):
            x[i * n:i * n + 4, i % 2] = [0.75, 0.9, -0.9, -0.75]
            if i:
                x[i * n - 4:i * n, 1 - i % 2] = [0.9, -0.95, 0.8, 0.97]
        def peaks():
            return daw._accurate_true_peaks(x, 0.8)
        with patch.object(daw, "_render_workers", return_value=1, create=True):
            truth = peaks()
        ids = set()
        resample = signal.resample_poly
        def record(*args, **kwargs):
            ids.add(threading.get_ident())
            return resample(*args, **kwargs)
        with patch.object(daw, "_render_workers", return_value=2, create=True), \
             patch.object(signal, "resample_poly", side_effect=record):
            actual = peaks()
        self.assertEqual(len(ids), 2)
        self.assertEqual(actual.tobytes(), truth.tobytes())

    def test_cached_peak_protection_depends_on_the_signal_and_both_ceilings(self):
        self.song["master"].update(normalize=True, loudness_target_lufs=-6, true_peak_ceiling_dbtp=-2)
        self.overs()
        first = self.render()
        original = Path(first["master_wav"]).read_bytes()
        with patch.object(daw, "_accurate_true_peaks", wraps=daw._accurate_true_peaks) as peaks:
            again = self.render()
            self.assertEqual(again["master"], first["master"])
            self.assertEqual(Path(again["master_wav"]).read_bytes(), original)
            self.assertEqual(peaks.call_count, 0)
            for changes in ({"true_peak_ceiling_dbtp": -3}, {"ceiling_db": -4}, {"gain_db": -1.047}):
                self.song["master"].update(changes)
                self.render()
                self.assertGreater(peaks.call_count, 0)
                peaks.reset_mock()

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

    def new_master(self):
        return dict(project.default_song("new")["master"], tail_pad_s=0)

    def stem(self, r):
        return sf.read(Path(r["master_wav"]).parent / "stems" / "a.wav", dtype="float32")[0]

    def overs(self, level=1.25):
        t = np.arange(4 * daw.S) / daw.S
        x = .05 * np.sin(2 * np.pi * 220 * t)
        for k in range(4):
            x[k * 6000:k * 6000 + 2400] += level * np.sin(2 * np.pi * 11999 * t[:2400] + np.pi / 4) * np.exp(-20 * t[:2400])
        sf.write(self.root / "a.wav", x, daw.S, subtype="FLOAT")

    def reference_true_peak(self, x):
        return 20 * np.log10(np.abs(signal.resample_poly(x, 16, 1, axis=0, window=("kaiser", 12.0))).max())

    def test_new_song_master_is_neutral_below_ceiling(self):
        self.song["master"] = self.new_master()
        self.assertEqual(self.song["master"]["limiter"], "true_peak")
        for level in (.1, .5):
            sf.write(self.root / "a.wav", level * np.sin(np.arange(daw.S) * 2 * np.pi * 1000 / daw.S), daw.S, subtype="FLOAT")
            r = self.render(encode_flac=True)
            np.testing.assert_array_equal(sf.read(r["master_wav"], dtype="float32")[0], self.stem(r))
            self.assertEqual(r["null_residual_max_abs"], 0.0)
            self.assertEqual(r["master"]["limiter"]["max_reduction_db"], 0.0)

    def test_new_song_master_holds_true_peak(self):
        self.song["master"] = self.new_master()
        self.overs()
        r = self.render(encode_flac=True)
        x = sf.read(r["master_wav"], dtype="float32")[0]
        self.assertGreater(self.reference_true_peak(self.stem(r)), 1.5)
        self.assertLessEqual(self.reference_true_peak(x), -1.0)
        self.assertLessEqual(r["master_true_peak_dbtp"], -1.0)
        self.assertGreater(r["master"]["limiter"]["max_reduction_db"], 2.5)
        settled = slice(int(2.5 * daw.S), int(3.9 * daw.S))
        np.testing.assert_array_equal(x[settled], self.stem(r)[settled])

    def test_true_peak_stage_settles_under_the_ceiling(self):
        self.overs()
        audio = np.repeat(sf.read(self.root / "a.wav", dtype="float32")[0][:, None], 2, axis=1)
        out, info = daw._true_peak_limit(audio, -1.0)
        self.assertLessEqual(self.reference_true_peak(out), -1.0)
        self.assertGreater(info["passes"], 1)

    def test_new_song_range_cut_holds_true_peak(self):
        self.song["master"] = self.new_master()
        t = np.arange(4 * daw.S) / daw.S
        sf.write(self.root / "a.wav", .86 * np.cos(2 * np.pi * 1000 * t), daw.S, subtype="FLOAT")
        r = self.render(encode_flac=True, start_bar=1, end_bar=1.5, preroll_s=.5)
        x = sf.read(r["master_wav"], dtype="float32")[0]
        self.assertGreater(abs(x[0, 0]), .7)
        self.assertLessEqual(self.reference_true_peak(x), -1.0)
        self.assertLessEqual(r["master_true_peak_dbtp"], -1.0)

    def high_rate_true_peak(self, x, half=512, up=32):
        taps = signal.firwin(2 * half * up + 1, 1 / up, window=("kaiser", 12.0)) * up
        padded = np.concatenate([np.zeros((8192, 2)), x, np.zeros((8192, 2))])
        return 20 * np.log10(max(np.abs(signal.upfirdn(taps, padded[:, c], up)).max() for c in range(2)))

    def test_new_song_holds_ceiling_on_a_high_rate_reconstruction(self):
        self.song["master"] = self.new_master()
        t = np.arange(4 * daw.S) / daw.S
        for freq in (22500, 23800):
            x = .05 * np.sin(2 * np.pi * 220 * t)
            x[4800:14400] += 1.2 * np.sin(2 * np.pi * freq * t[:9600] + .3) * np.hanning(9600)
            sf.write(self.root / "a.wav", x, daw.S, subtype="FLOAT")
            for sound, kw in ((s, kw) for s in (project.SOUND_REVISION, 2) for kw in ({}, dict(start_bar=.02, end_bar=.5))):
                self.song["sound"] = sound
                r = self.render(encode_flac=True, **kw)
                self.assertLessEqual(self.high_rate_true_peak(sf.read(r["master_flac"], always_2d=True)[0]), -1.0)
                # The older limiter needs the safety stage here; the core's holds the ceiling by itself.
                if sound == 2:
                    self.assertGreater(r["master"]["true_peak_check"]["reduced_frames"], 0)

    def ideal_true_peak(self, x, up=32):
        live = np.flatnonzero(np.abs(x).max(axis=1) > 0)
        x = x[live[0]:live[-1] + 1]
        padded = np.concatenate([np.zeros((1 << 15, 2)), x, np.zeros(((1 << 15) + len(x) % 2, 2))])
        spectrum = np.fft.rfft(padded, axis=0)
        spectrum[-1] *= .5
        return 20 * np.log10(np.abs(np.fft.irfft(spectrum, len(padded) * up, axis=0)).max() * up)

    def test_new_song_holds_ceiling_on_a_steady_tone_near_nyquist(self):
        self.song["master"] = self.new_master()
        t = np.arange(daw.S) / daw.S
        x = np.zeros(4 * daw.S)
        x[4800:28800] = 10 ** (-.5 / 20) * np.sin(2 * np.pi * 23950 * t[:24000] + .4)
        sf.write(self.root / "a.wav", x, daw.S, subtype="FLOAT")
        r = self.render(encode_flac=True)
        self.assertLessEqual(self.ideal_true_peak(sf.read(r["master_flac"], always_2d=True)[0]), -1.0)

    def test_new_song_normalize_stays_under_target_and_ceiling(self):
        self.song["master"] = dict(self.new_master(), normalize=True, loudness_target_lufs=-9.0)
        self.overs(.8)
        r = self.render(measure_loudness=True)
        self.assertLessEqual(self.reference_true_peak(sf.read(r["master_wav"], dtype="float32")[0]), -1.0)
        self.assertLessEqual(r["loudness"]["lufs"], -9.0 + .05)
        self.assertEqual(r["master"]["limiter"]["mode"], "true_peak")

    def test_normalize_ceiling_holds_when_the_master_ceiling_is_off_or_looser(self):
        noise = .3 * np.random.default_rng(1).standard_normal(daw.S * 3 // 2)
        sf.write(self.root / "a.wav", noise, daw.S, subtype="FLOAT")
        for ceiling in (None, -.3, 3.0):
            with self.subTest(ceiling=ceiling):
                self.song["master"] = dict(self.new_master(), ceiling_db=ceiling, normalize=True,
                                           loudness_target_lufs=-8.0, true_peak_ceiling_dbtp=-3.0)
                r = self.render()
                self.assertLessEqual(self.reference_true_peak(sf.read(r["master_wav"], dtype="float32")[0]), -2.95)

    def test_a_ceiling_that_is_not_a_number_is_named(self):
        for ceiling in (float("nan"), float("-inf"), float("inf")):
            self.song["master"] = dict(self.new_master(), ceiling_db=ceiling)
            with self.subTest(ceiling=ceiling), self.assertRaisesRegex(ValueError, "ceiling_db"):
                self.render()

    def test_saved_songs_keep_the_maximizer(self):
        for master in (dict(ceiling_db=-1.0), dict(ceiling_db=-1.0, limiter="maximizer")):
            self.song["master"] = dict(gain_db=0.0, tail_pad_s=0, sidechain=None, fx=[], normalize=False, reference=None, **master)
            saved = dict(self.song["master"])
            r = self.render(encode_flac=True)
            want = daw.classic_fx.Limiter(threshold_db=-1.0, release_ms=80.0).process(
                np.ascontiguousarray(self.stem(r).T), daw.S, reset=True).T
            want = want * np.nextafter(np.float32(10 ** (-1 / 20) / np.abs(want).max()), np.float32(0))
            np.testing.assert_array_equal(sf.read(r["master_wav"], dtype="float32")[0], want.astype(np.float32))
            self.assertEqual(r["master"]["limiter"]["mode"], "maximizer")
            self.assertEqual(project.load_song(self.root)["master"], saved)

    def fixed_master(self, **extra):
        return dict(self.new_master(), limiter="fixed_gain", **extra)

    def test_turning_the_whole_song_down_is_one_gain_on_every_sample(self):
        self.song["master"] = self.fixed_master()
        self.overs()
        r = self.render(encode_flac=True)
        x = sf.read(r["master_wav"], dtype="float32")[0]
        stem, gain_db = self.stem(r), r["master"]["limiter"]["gain_db"]
        self.assertEqual(r["master"]["limiter"]["mode"], "fixed_gain")
        self.assertLess(gain_db, -2.5)
        np.testing.assert_allclose(x, stem * np.float32(10 ** (gain_db / 20)), rtol=0, atol=2e-7)
        self.assertLessEqual(self.reference_true_peak(x), -1.0)
        self.assertGreater(self.reference_true_peak(x), -1.05, "turned down no further than the highest peak needs")
        # The planted fake: the limiter leaves the quiet part alone, so one gain does not describe it.
        self.song["master"] = self.new_master()
        limited = sf.read(self.render()["master_wav"], dtype="float32")[0]
        self.assertGreater(np.abs(limited - stem * np.float32(10 ** (gain_db / 20))).max(), 0.01)

    def test_turning_the_whole_song_down_is_one_gain_where_the_core_mixes(self):
        self.overs()
        self.song["master"] = dict(self.fixed_master(), mix="core", ceiling_db=None, true_peak_ceiling_dbtp=None)
        plain = sf.read(self.render()["master_wav"], dtype="float32")[0]
        self.song["master"] = dict(self.fixed_master(), mix="core")
        r = self.render()
        x = sf.read(r["master_wav"], dtype="float32")[0]
        gain = np.float32(10 ** (r["master"]["limiter"]["gain_db"] / 20))
        np.testing.assert_allclose(x, plain * gain, rtol=0, atol=2e-7)
        self.assertLessEqual(self.reference_true_peak(x), -1.0)
        self.assertLess(r["master"]["limiter"]["gain_db"], -2.5)

    def test_turning_the_whole_song_down_keeps_every_peak_when_it_normalises(self):
        self.overs(.8)
        self.song["master"] = self.fixed_master(ceiling_db=None, normalize=True, loudness_target_lufs=-6.0, true_peak_ceiling_dbtp=-1.0)
        r = self.render(measure_loudness=True)
        x, stem = sf.read(r["master_wav"], dtype="float32")[0], self.stem(r)
        a, b = x.ravel().astype(np.float64), stem.ravel().astype(np.float64)
        gain = float(np.dot(a, b) / np.dot(b, b))
        np.testing.assert_allclose(x, stem * np.float32(gain), rtol=0, atol=5e-7)
        self.assertLessEqual(self.reference_true_peak(x), -1.0)

    def test_turning_the_whole_song_down_leaves_a_quiet_song_alone(self):
        self.song["master"] = self.fixed_master()
        sf.write(self.root / "a.wav", .5 * np.sin(np.arange(daw.S) * 2 * np.pi * 1000 / daw.S), daw.S, subtype="FLOAT")
        r = self.render(encode_flac=True)
        np.testing.assert_array_equal(sf.read(r["master_wav"], dtype="float32")[0], self.stem(r))
        self.assertEqual(r["master"]["limiter"]["gain_db"], 0.0)

    def test_turning_the_whole_song_down_holds_the_loudness_target_ceiling(self):
        noise = .3 * np.random.default_rng(1).standard_normal(daw.S * 3 // 2)
        sf.write(self.root / "a.wav", noise, daw.S, subtype="FLOAT")
        for ceiling in (None, -.3):
            with self.subTest(ceiling=ceiling):
                self.song["master"] = self.fixed_master(ceiling_db=ceiling, normalize=True,
                                                        loudness_target_lufs=-8.0, true_peak_ceiling_dbtp=-3.0)
                r = self.render(measure_loudness=True)
                self.assertLessEqual(self.reference_true_peak(sf.read(r["master_wav"], dtype="float32")[0]), -3.0)
                self.assertLessEqual(r["loudness"]["lufs"], -8.0 + .05)

    def test_ceiling_off_is_a_plain_sum(self):
        for limiter in (None, "true_peak", "maximizer"):
            self.song["master"] = dict(self.new_master(), ceiling_db=None)
            if limiter is None:
                del self.song["master"]["limiter"]
            else:
                self.song["master"]["limiter"] = limiter
            r = self.render()
            self.assertEqual(r["null_residual_max_abs"], 0.0)
            self.assertIsNone(r["master"]["limiter"])

    def many_parts(self, count, rng):
        """count stems: a loud one, its exact inverse, then quiet ones 35 to 60 octaves down, one sent to a reverb.

        Their float32 sum depends on the order the parts are added in."""
        self.tracks.clear()
        self.song["returns"] = {"room": {"chain": "builtin:room", "gain_db": 0.0}}
        n = 2 * 2 * daw.S
        for i in range(count):
            x = -x if i == 1 else (rng.standard_normal((n, 2)) * 2.0 ** (-1 if i == 0 else rng.integers(-60, -35, (n, 2)))).astype(np.float32)
            sf.write(self.root / f"p{i}.wav", x, daw.S, subtype="FLOAT")
            self.tracks[f"p{i}"] = dict(id=f"p{i}", kind="stem", source=f"p{i}.wav", sends={"room": -12.0} if i == 2 else {})
        return n * 2 * 4

    def test_mix_holds_each_part_once(self):
        rng = np.random.default_rng(39)
        peaks = {}
        with patch.object(daw, "_MIX_BLOCK", 4096, create=True):
            for count in (4, 16):
                one_part = self.many_parts(count, rng)
                self.render()
                tracemalloc.start()
                self.render()
                peaks[count] = tracemalloc.get_traced_memory()[1] / one_part
                tracemalloc.stop()
        self.assertLess(peaks[16] - peaks[4], 1.5 * 12)

    def test_mix_adds_every_frame_in_track_order(self):
        rng = np.random.default_rng(40)
        self.many_parts(17, rng)
        with patch.object(daw, "_MIX_BLOCK", 4099, create=True):
            r = self.render()
        out = self.root / "renders" / "latest"
        parts = [sf.read(out / "stems" / f"{tid}.wav", dtype="float32")[0] for tid in r["track_stats"]]
        parts += [sf.read(out / "returns" / f"{bus}.wav", dtype="float32")[0] for bus in r["return_stats"]]
        self.assertEqual(len(parts), 18)
        master = sf.read(out / "master.wav", dtype="float32")[0]
        whole = np.sum(parts, axis=0, dtype=np.float64).astype(np.float32)
        np.testing.assert_array_equal(master.view(np.uint32), whole.view(np.uint32))
        self.assertFalse(np.array_equal(whole, np.sum(parts[::-1], axis=0, dtype=np.float64).astype(np.float32)))
        self.assertEqual(r["null_residual_max_abs"], float(np.max(np.abs(master - np.sum(parts, axis=0, dtype=np.float32)))))

    def test_blocked_sums_match_the_whole_array_sums(self):
        rng = np.random.default_rng(41)
        block = 4096
        with patch.object(daw, "_MIX_BLOCK", block):
            for count in (1, 2, 7, 8, 9, 17):
                for n in (1, block - 1, block, block + 1, 3 * block + 5):
                    with self.subTest(count=count, n=n):
                        parts = [(rng.standard_normal((n, 2)) * 2.0 ** rng.integers(-60, 0, (n, 2))).astype(np.float32)
                                 for _ in range(count)]
                        parts[-1] = -parts[0] if count > 1 else parts[-1]
                        whole = np.sum(parts, axis=0, dtype=np.float64).astype(np.float32)
                        got = daw._mix_sum(parts, np.float64, np.float32)
                        self.assertEqual(got.dtype, np.float32)
                        np.testing.assert_array_equal(got.view(np.uint32), whole.view(np.uint32))
                        master = whole + np.float32(2.0 ** -30)
                        self.assertEqual(daw._null_residual(master, parts),
                                         float(np.max(np.abs(master - np.sum(parts, axis=0, dtype=np.float32)))))
            with self.assertRaisesRegex(ValueError, "inhomogeneous"):
                daw._mix_sum([np.zeros((5, 2), np.float32), np.zeros((6, 2), np.float32)], np.float64, np.float32)

    def test_candidate_limiter_setting(self):
        base = self.new_master()
        self.assertEqual(daw._clean_candidate_master(base, {"limiter": "maximizer"}, "c")["limiter"], "maximizer")
        with self.assertRaisesRegex(ValueError, "limiter"):
            daw._clean_candidate_master(base, {"limiter": "louder"}, "c")

    def test_buffered(self):
        with self.assertRaisesRegex(ValueError, "automation"):
            daw._apply_fx_stages_automated(np.ones((5000, 2), "f"), [daw.classic_fx.MP3Compressor()],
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
        fake = self.root / "test.vst3"
        fake.write_bytes(b"fixture")
        self.midi(type="vst3", path=str(fake))
        (self.root / "sitecustomize.py").write_text(  # a plug-in host that prints NaN
            "import sys, types, numpy as np\n"
            "def load_plugin(*a):\n return lambda *a, **k: np.full((2,96000),np.nan,dtype='f')\n"
            "sys.modules['plugin_host'] = types.SimpleNamespace(load_plugin=load_plugin, source_hash=lambda: 'stub')\n",
            encoding="utf-8")
        with patch.dict(os.environ, {"PYTHONPATH": str(self.root)}):
            r = self.render(vst_host_mode="process")
        self.assertIn("finite", r["track_errors"]["b"])


if __name__ == "__main__":
    unittest.main()
