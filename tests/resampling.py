"""Imported audio at other rates reaches 48 kHz without aliasing, images, droop or drift.

Expectations are independent of the converter: each tone or partial is
evaluated analytically on the 48 kHz clock, and content at or above 24 kHz in
the source must stay below -140 dBFS instead of folding back.
"""
import errno
import json
import math
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np
from scipy import signal
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import compare
import daw
import ingest
import project
import resampling

S = 48000
LEVEL = 0.5  # -6 dBFS


def tones(rate, freqs, seconds=1.0, level=LEVEL):
    t = np.arange(int(seconds * rate)) / rate
    return sum(level * np.sin(2 * np.pi * f * t) for f in freqs)


def fit(y, f, lo=S // 4, n=S // 2):
    """Amplitude (dB re LEVEL), phase error (degrees) and residual of a tone on the 48 kHz clock."""
    seg = np.asarray(y[lo : lo + n], dtype=np.float64)
    t = np.arange(lo, lo + n) / S
    basis = np.stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)], 1)
    c, *_ = np.linalg.lstsq(basis, seg, rcond=None)
    return 20 * math.log10(math.hypot(*c) / LEVEL), math.degrees(math.atan2(c[1], c[0])), seg - basis @ c


def worst_dbfs(residual):
    """Largest spectral line in a residual, in dBFS for a sine."""
    w = signal.windows.blackmanharris(len(residual))
    spec = np.abs(np.fft.rfft(residual * w)) / (w.sum() / 2)
    return 20 * math.log10(max(float(spec.max()), 1e-20))


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "song"
        policy = patch.dict(os.environ, {"PAWMUSIC_TRUSTED_PLUGIN_DIRS": json.dumps([tmp.name])})
        policy.start()
        self.addCleanup(policy.stop)
        for name in ("current_branch", "current_commit"):
            mock = patch.object(project, name, return_value="test")
            mock.start()
            self.addCleanup(mock.stop)
        project.init_song(self.root, name="rates", bpm=120.0, bars=2)

    def stem(self, x, rate, subtype="FLOAT"):
        """The track's stem from a real render of a stem source at rate."""
        sf.write(self.root / "takes" / "src.wav", np.stack([x, x], 1), rate, subtype=subtype)
        song = project.load_song(self.root)
        song["master"].update(ceiling_db=None, true_peak_ceiling_dbtp=None, tail_pad_s=0)
        song["tracks"] = {"a": dict(id="a", kind="stem", source="takes/src.wav")}
        project.save_song(self.root, song)
        r = daw.render_song(self.root, encode_flac=False, measure_loudness=False, use_cache=False)
        y, sr = sf.read(Path(r["master_wav"]).parent / "stems" / "a.wav", dtype="float64", always_2d=True)
        self.assertEqual(sr, S)
        return y


class RenderedStemTests(Fixture):
    def test_ultrasonic_content_of_a_96k_stem_does_not_fold_back(self):
        y = self.stem(tones(96000, [1000, 26000, 30000, 40000], 2.0), 96000)
        gain, phase, residual = fit(y[:, 0], 1000)
        self.assertLess(abs(gain), 1e-4)
        self.assertLess(abs(phase), 1e-3)
        # 26, 30 and 40 kHz would alias to 22, 18 and 8 kHz.
        self.assertLess(worst_dbfs(residual), -140)

    def test_192k_and_88k_stems_reject_everything_above_24k(self):
        for rate in (192000, 88200):
            with self.subTest(rate=rate):
                y = self.stem(tones(rate, [3000, 25000, 50000], 2.0), rate)
                gain, phase, residual = fit(y[:, 1], 3000)
                self.assertLess(abs(gain), 1e-4)
                self.assertLess(abs(phase), 1e-3)
                self.assertLess(worst_dbfs(residual), -140)

    def test_96k_stem_keeps_the_top_of_the_band(self):
        y = self.stem(tones(96000, [21500], 2.0), 96000)
        gain, phase, residual = fit(y[:, 0], 21500)
        self.assertLess(abs(gain), 1e-3)
        self.assertLess(abs(phase), 1e-3)
        self.assertLess(worst_dbfs(residual), -140)

    def test_44k_stem_is_flat_to_20k_without_images(self):
        for f in (1000, 10000, 19900):
            with self.subTest(f=f):
                y = self.stem(tones(44100, [f], 2.0), 44100)
                gain, phase, residual = fit(y[:, 0], f)
                self.assertLess(abs(gain), 1e-3)
                self.assertLess(abs(phase), 1e-3)
                # The image of f lands at 44.1 kHz - f, folded to 48 kHz - (44.1 kHz - f) is out of band;
                # the in-band image is at 44.1 kHz - f.
                self.assertLess(worst_dbfs(residual), -130)

    def test_48k_source_is_bit_exact_and_aligned(self):
        x = np.zeros(S * 2, dtype=np.float32)
        x[12345] = 0.5
        x[S : S + 4800] = tones(S, [997], 0.1).astype(np.float32)
        loaded = daw._load_audio_stereo_48k(self._write(x, S))
        np.testing.assert_array_equal(loaded, np.stack([x, x], 1))
        # The render adds only the float32 rounding of the centre pan law.
        y = self.stem(x, S)
        np.testing.assert_allclose(y[: len(x), 0], x, rtol=2.5e-7, atol=0)

    def test_impulse_keeps_its_time_and_gain(self):
        # A click at 1.25 s in a 44.1 kHz file must peak at 1.25 s on the 48 kHz grid.
        x = np.zeros(int(2.0 * 44100))
        x[int(1.25 * 44100)] = 0.5
        y = self.stem(x, 44100)[:, 0]
        self.assertEqual(int(np.argmax(np.abs(y))), int(1.25 * S))
        # DC (a held level) keeps its exact gain.
        y = self.stem(np.full(int(2.0 * 44100), 0.25), 44100)[:, 0]
        self.assertLess(abs(y[S // 2 : S].mean() / 0.25 - 1), 1e-6)

    def test_length_and_24_bit_sources(self):
        y = self.stem(tones(96000, [1000, 30000], 1.0), 96000, subtype="PCM_24")
        gain, _, residual = fit(y[:, 0], 1000, lo=S // 8, n=S // 4)
        self.assertLess(abs(gain), 1e-4)
        self.assertLess(worst_dbfs(residual), -135)

    def test_unusual_rates_convert_without_error_or_drift(self):
        for rate in (11025, 22050, 37800, 47999):
            with self.subTest(rate=rate):
                x = tones(rate, [440], 1.0)
                y = daw._load_audio_stereo_48k(self._write(x, rate))
                self.assertEqual(len(y), math.ceil(len(x) * S / rate))
                gain, phase, _ = fit(y[:, 0], 440, lo=S // 4, n=S // 4)
                self.assertLess(abs(gain), 1e-3)
                self.assertLess(abs(phase), 1e-2)

    def _write(self, x, rate):
        path = self.tmp / f"in_{rate}.wav"
        sf.write(path, x, rate, subtype="FLOAT")
        return path

    def test_converter_is_part_of_the_cached_stem_key(self):
        names = {p.name for p in daw._engine_source_files()}
        self.assertIn("resampling.py", names)

    def test_converted_source_is_cached_exactly_and_keyed_on_the_code(self):
        cache = self.tmp / "cache"
        path = self._write(np.stack([tones(96000, [1000, 30000], 1.0)] * 2, 1), 96000)
        fresh = daw._load_audio_stereo_48k(path)
        first = daw._load_audio_stereo_48k(path, cache)
        np.testing.assert_array_equal(first, fresh)
        [kept] = cache.glob("source48_*.wav")
        with patch.object(daw.resampling, "to_48k", side_effect=AssertionError("converted again")):
            np.testing.assert_array_equal(daw._load_audio_stereo_48k(path, cache), fresh)
        with patch.object(daw, "_engine_source_hash", return_value="changed converter"):
            daw._load_audio_stereo_48k(path, cache)
        self.assertEqual(len(list(cache.glob("source48_*.wav"))), 2)
        kept.write_bytes(b"truncated")
        np.testing.assert_array_equal(daw._load_audio_stereo_48k(path, cache), fresh)
        np.testing.assert_array_equal(sf.read(kept, dtype="float32")[0], fresh)
        # A readable but shortened entry must not cut the tail off the source.
        sf.write(kept, fresh[: len(fresh) // 2], S, subtype="FLOAT")
        np.testing.assert_array_equal(daw._load_audio_stereo_48k(path, cache), fresh)
        np.testing.assert_array_equal(sf.read(kept, dtype="float32")[0], fresh)

    def test_a_save_during_conversion_never_files_another_take_under_this_one(self):
        if os.name == "nt":
            self.skipTest("Windows does not replace a file that is open")
        x = np.stack([tones(96000, [1000], 0.5)] * 2, 1)
        path = self._write(x, 96000)
        first_take = path.read_bytes()
        expected = daw._load_audio_stereo_48k(path)
        other = self.tmp / "other.wav"
        sf.write(other, -x, 96000, subtype="FLOAT")
        second_take = other.read_bytes()
        real = daw._engine_source_hash

        def replaced():  # another program saves through a temporary file
            other.write_bytes(second_take)
            os.replace(other, path)
            return real()

        def rewritten():  # another program saves into the file itself and keeps its time
            path.write_bytes(second_take)
            os.utime(path, ns=(0, 0))
            return real()

        for number, save in enumerate((replaced, rewritten)):
            with self.subTest(save=save.__name__):
                cache = self.tmp / f"cache{number}"
                path.write_bytes(first_take)
                os.utime(path, ns=(0, 0))  # an earlier save
                with patch.object(daw, "_engine_source_hash", save):
                    if save is rewritten:  # what was read is neither take, so no render may keep it
                        with self.assertRaisesRegex(RuntimeError, "changed while it was read"):
                            daw._load_audio_stereo_48k(path, cache)
                    else:
                        daw._load_audio_stereo_48k(path, cache)
                path.write_bytes(first_take)
                np.testing.assert_array_equal(daw._load_audio_stereo_48k(path, cache), expected)

    def test_a_render_that_reads_a_changing_source_keeps_nothing_of_it(self):
        x = tones(96000, [1000], 0.5)
        other = self.tmp / "other.wav"
        sf.write(other, np.stack([-x, -x], 1), 96000, subtype="FLOAT")
        second_take = other.read_bytes()
        real = daw._convert_stereo_48k

        def rewritten(source):  # another program saves into the file while it is converted
            (self.root / "takes" / "src.wav").write_bytes(second_take)
            return real(source)

        sf.write(self.root / "takes" / "src.wav", np.stack([x, x], 1), 96000, subtype="FLOAT")
        song = project.load_song(self.root)
        song["tracks"] = {"a": dict(id="a", kind="stem", source="takes/src.wav")}
        project.save_song(self.root, song)
        with patch.object(daw, "_convert_stereo_48k", rewritten):
            with self.assertRaisesRegex(RuntimeError, "changed while it was read"):
                daw.render_song(self.root, encode_flac=False, measure_loudness=False)
        self.assertEqual(list((self.root / ".paw_cache").glob("*.wav")), [])

    def test_48k_source_is_never_copied_into_the_cache(self):
        cache = self.tmp / "cache"
        daw._load_audio_stereo_48k(self._write(tones(S, [1000], 0.5), S), cache)
        self.assertFalse(cache.exists() and any(cache.iterdir()))

    def test_warm_render_reads_the_converted_source(self):
        x = tones(96000, [1000, 30000], 2.0)
        cold = self.stem(x, 96000)
        with patch.object(daw.resampling, "to_48k", side_effect=AssertionError("converted again")):
            r = daw.render_song(self.root, encode_flac=False, measure_loudness=False)
        self.assertEqual(r["cached_tracks"], ["a"])
        warm = sf.read(Path(r["master_wav"]).parent / "stems" / "a.wav", dtype="float64", always_2d=True)[0]
        np.testing.assert_array_equal(warm, cold)


class ImportTests(Fixture):
    def take(self, x, rate, **kw):
        src = self.tmp / f"raw_{rate}.wav"
        sf.write(src, x if kw.get("mono") else np.stack([x, x], 1), rate, subtype="FLOAT")
        stats = ingest.import_audio(self.root, src, name=f"t{rate}", **kw)
        self.assertEqual(stats["sample_rate"], S)
        return sf.read(stats["file"], dtype="float64", always_2d=True)[0]

    def test_imported_96k_take_has_no_alias(self):
        y = self.take(tones(96000, [1000, 26000, 30000], 2.0), 96000)
        gain, phase, residual = fit(y[:, 0], 1000)
        self.assertLess(abs(gain), 1e-4)
        self.assertLess(abs(phase), 1e-3)
        self.assertLess(worst_dbfs(residual), -135)

    def test_imported_44k_take_is_flat_to_20k(self):
        y = self.take(tones(44100, [19900], 2.0), 44100, mono=True)
        self.assertEqual(y.shape[1], 1)
        gain, _, residual = fit(y[:, 0], 19900)
        self.assertLess(abs(gain), 1e-3)
        self.assertLess(worst_dbfs(residual), -130)

    def test_imported_48k_take_keeps_its_samples(self):
        x = (np.random.default_rng(3).standard_normal(S) * 0.1).astype(np.float32)
        y = self.take(x, S)
        np.testing.assert_array_equal(y[:, 0].astype(np.float32), x)

    def test_a_deadline_that_passes_while_a_wav_is_read_stops_the_reading(self):
        deadline = resampling.Deadline(None)
        deadline.timeout = 1
        read = []

        def data():
            for i in range(5):
                read.append(i)
                deadline.expired = i >= 1
                yield np.zeros((1000, 2), np.float32)

        with self.assertRaises(subprocess.TimeoutExpired):
            resampling._write_48k((8000, 2, data()), self.tmp / "out.wav", deadline)
        self.assertEqual(read, [0, 1])

    def test_existing_take_is_not_overwritten(self):
        self.take(tones(96000, [1000]), 96000)
        src = self.tmp / "raw_96000.wav"
        target, = (self.root / "recordings").glob("t96000-*.wav")
        before = target.read_bytes()
        sf.write(src, tones(96000, [2000]), 96000, subtype="FLOAT")
        other = ingest.import_audio(self.root, src, name="t96000")
        self.assertNotEqual(Path(other["file"]), target.resolve())
        self.assertEqual(target.read_bytes(), before)


def plain_wav(path, channels):
    """Samples and rate of the libsndfile read decode_48k would use, or None."""
    found = resampling._plain_wav(path, channels)
    return None if found is None else (np.concatenate(list(found[2])), found[0])


def ffmpeg_decode(path, channels):
    """Samples and rate of decode_48k's ffmpeg decode."""
    with resampling._ffmpeg_source(path, channels, (), (), resampling.Deadline(None)) as (rate, _, blocks):
        return np.concatenate(list(blocks)), rate


class EngineTests(unittest.TestCase):
    """The block engine computes resample_poly's sum over the same taps, edges and tails included."""

    def test_block_engine_matches_resample_poly_on_the_same_taps(self):
        rng = np.random.default_rng(5)
        for rate in (8000, 11025, 22050, 32000, 37800, 44100, 64000, 88200, 96000, 192000, 384000, 47999):
            up, down, h = resampling.design(rate)
            for n in (1, 2, 147, 1001, 1024 * 64 + 3, 3 * rate // 10 + 7):
                with self.subTest(rate=rate, n=n):
                    x = rng.standard_normal(n)
                    x[0], x[-1] = 1.0, -1.0
                    got = resampling.to_48k(x.astype(np.float32).astype(np.float64), rate)
                    ref = signal.resample_poly(x.astype(np.float32).astype(np.float64), up, down, window=h)
                    self.assertEqual(got.shape, ref.shape)
                    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-14)

    def test_silence_stays_exactly_silent(self):
        for rate in (44100, 96000, 22050):
            y = resampling.to_48k(np.zeros((rate // 3, 2), dtype=np.float32), rate)
            self.assertFalse(np.any(y))

    def test_wav_files_decode_exactly_like_ffmpeg(self):
        x = np.clip(np.random.default_rng(9).standard_normal((44101, 2)) * 0.3, -1, 1)
        x[0], x[1] = (1.0, -1.0), (-1.0, 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            for container, subtype in (("WAV", "PCM_U8"), ("WAV", "PCM_16"), ("WAV", "PCM_24"), ("WAV", "PCM_32"),
                                       ("WAV", "FLOAT"), ("WAV", "DOUBLE"), ("WAVEX", "PCM_24"), ("WAVEX", "FLOAT")):
                for channels in (1, 2):
                    with self.subTest(container=container, subtype=subtype, channels=channels):
                        path = Path(tmp) / f"{container}_{subtype}_{channels}.wav"
                        sf.write(path, x[:, :channels], 44100, format=container, subtype=subtype)
                        fast = plain_wav(path, channels)
                        slow = ffmpeg_decode(path, channels)
                        self.assertIsNotNone(fast)
                        self.assertEqual(fast[1], slow[1])
                        np.testing.assert_array_equal(fast[0].view(np.uint32), slow[0].view(np.uint32))

    def test_files_ffmpeg_would_remix_or_decode_differently_take_the_ffmpeg_path(self):
        x = np.clip(np.random.default_rng(10).standard_normal((44101, 2)) * 0.3, -1, 1)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sf.write(tmp / "mono.wav", x[:, 0], 44100, subtype="PCM_24")
            sf.write(tmp / "lossy.ogg", x, 44100, format="OGG", subtype="VORBIS")
            sf.write(tmp / "lossless.flac", x, 44100, subtype="PCM_24")
            sf.write(tmp / "lossless.aiff", x, 44100, subtype="PCM_24")
            sf.write(tmp / "masked.wav", x, 44100, format="WAVEX", subtype="PCM_24")
            masked = bytearray((tmp / "masked.wav").read_bytes())
            fmt = masked.index(b"fmt ") + 8
            self.assertEqual(masked[fmt + 20 : fmt + 24], (3).to_bytes(4, "little"))
            masked[fmt + 20 : fmt + 24] = (0x4 | 0x8).to_bytes(4, "little")
            (tmp / "masked.wav").write_bytes(masked)
            empty = bytearray((tmp / "mono.wav").read_bytes())
            data = empty.index(b"data") + 4
            empty[data : data + 4] = bytes(4)
            (tmp / "unsized.wav").write_bytes(empty)
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(tmp / "lossless.flac"), "-af",
                            "aformat=channel_layouts=FC+LFE", "-c:a", "flac", str(tmp / "masked.flac")], check=True)
            for name, channels in (("mono.wav", 2), ("lossy.ogg", 2), ("lossless.flac", 2), ("lossless.aiff", 2),
                                   ("masked.wav", 2), ("masked.flac", 2), ("unsized.wav", 1)):
                with self.subTest(name=name):
                    self.assertIsNone(plain_wav(tmp / name, channels))
            for name in ("masked.wav", "masked.flac"):
                remixed, _ = ffmpeg_decode(tmp / name, 2)
                self.assertGreater(np.abs(remixed - sf.read(tmp / name, dtype="float32")[0]).max(), 0.1)
            self.assertEqual(len(ffmpeg_decode(tmp / "unsized.wav", 1)[0]), len(x))


class StreamingTests(unittest.TestCase):
    """Conversion runs block by block in bounded memory with the result of one call."""

    def test_any_push_sizes_give_the_bits_of_one_push(self):
        rng = np.random.default_rng(12)
        for rate in (11025, 44100, 88200, 96000, 192000, 47999):
            whole = resampling.blocks(rate)
            edge = resampling.BLOCK_CHUNK * whole[2] if whole else 4096
            for n in (1, 5, edge - 1, edge, edge + 1, 2 * edge + 7, resampling.READ_FRAMES + 3):
                with self.subTest(rate=rate, n=n):
                    x = rng.standard_normal((n, 2)).astype(np.float32)
                    one = resampling.Converter(rate, 2)
                    expected = np.concatenate([one.push(x), one.finish()])
                    many = resampling.Converter(rate, 2)
                    parts, at = [], 0
                    for size in rng.choice([0, 1, 3, 1000, edge - 1, edge + 1], size=4 * n // edge + 8):
                        parts.append(many.push(x[at : at + size]))
                        at += size
                    parts += [many.push(x[at:]), many.finish()]
                    got = np.concatenate(parts)
                    self.assertEqual(got.shape, (math.ceil(n * S / rate), 2))
                    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))

    def test_import_and_stem_memory_do_not_grow_with_the_source(self):
        peaks = {}
        with tempfile.TemporaryDirectory() as tmp:
            for seconds in (10, 20):
                src = Path(tmp) / f"long_{seconds}.wav"
                sf.write(src, np.random.default_rng(seconds).standard_normal((192000 * seconds, 2)).astype(np.float32) * 0.1,
                         192000, subtype="FLOAT")
                tracemalloc.start()
                resampling.decode_48k(src, Path(tmp) / f"take_{seconds}.wav", 2)
                imported = tracemalloc.get_traced_memory()[1]
                tracemalloc.reset_peak()
                stem = daw._load_audio_stereo_48k(src, Path(tmp) / "cache")
                loaded = tracemalloc.get_traced_memory()[1] - stem.nbytes
                tracemalloc.stop()
                peaks[seconds] = (imported, loaded)
        for seconds, (imported, loaded) in peaks.items():
            with self.subTest(seconds=seconds):
                self.assertLess(imported, 32 << 20)
                self.assertLess(loaded, 32 << 20)
        self.assertLess(peaks[20][0] - peaks[10][0], 4 << 20)
        self.assertLess(peaks[20][1] - peaks[10][1], 4 << 20)

    def test_take_stats_are_read_in_pieces_with_the_bits_of_the_whole_take(self):
        rng = np.random.default_rng(14)
        with tempfile.TemporaryDirectory() as tmp, patch.object(ingest, "STATS_LEAF", 136):
            for frames, channels in ((1, 1), (5, 2), (67, 2), (68, 2), *((n, 1 + n % 2) for n in range(1001, 35000, 1499))):
                with self.subTest(frames=frames, channels=channels):
                    path = Path(tmp) / f"take_{frames}_{channels}.wav"
                    x = (rng.standard_normal((frames, channels)) * rng.uniform(0.01, 1)).astype(np.float32)
                    sf.write(path, x, S, subtype="FLOAT")
                    with sf.SoundFile(str(path)) as f:
                        got = ingest._square_sum(f, 0, x.size)
                    self.assertEqual(got, np.sum(np.square(x, dtype=np.float64)))
                    stats = ingest._audio_stats(path)
                    self.assertEqual(stats["frames"], frames)
                    self.assertEqual(stats["rms_dbfs"], round(float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))))), 2))
                    self.assertEqual(stats["peak_dbfs"], round(float(20 * np.log10(np.max(np.abs(x)))), 2))

    def test_overlapping_imports_of_one_name_never_lose_or_misreport_a_take(self):
        rng = np.random.default_rng(15)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sources, expected = {}, {}
            for name, frames in (("a_large", 44100 * 4), ("a_tiny", 50), ("b", 44100 * 6)):
                sources[name] = tmp / f"{name}.wav"
                sf.write(sources[name], (rng.standard_normal((frames, 2)) * 0.2).astype(np.float32), 44100, subtype="FLOAT")
                resampling.decode_48k(sources[name], tmp / f"alone_{name}.wav", 2)
                expected[name] = (tmp / f"alone_{name}.wav").read_bytes()
            for when in ("before_writer", "after_writer_opens_then_a_fails"):
                for a in ("a_large", "a_tiny"):
                    with self.subTest(when=when, a=a):
                        take = tmp / f"{when}_{a}" / "take.wav"
                        take.parent.mkdir()
                        outcome = {}

                        def import_b():
                            outcome["b"] = "failed"
                            try:
                                resampling.decode_48k(sources["b"], take, 2)
                                outcome["b"] = "ok"
                            except RuntimeError:
                                pass

                        def launch(command, open_child=resampling.open_child, **options):
                            if "f32le" in command and "b" not in outcome:
                                import_b()
                            return open_child(command, **options)

                        def failing(*args, convert=resampling.convert_blocks):
                            blocks = convert(*args)
                            if "b" in outcome:
                                yield from blocks
                                return
                            yield next(blocks)
                            import_b()
                            raise RuntimeError("conversion failed")

                        hook = (patch.object(resampling, "open_child", launch) if when == "before_writer"
                                else patch.object(resampling, "convert_blocks", failing))
                        with hook:
                            try:
                                resampling.decode_48k(sources[a], take, 2)
                                outcome[a] = "ok"
                            except RuntimeError:
                                outcome[a] = "failed"
                        winners = [name for name, result in outcome.items() if result == "ok"]
                        self.assertLessEqual(len(winners), 1, outcome)
                        self.assertEqual(take.exists(), bool(winners), outcome)
                        if winners:
                            self.assertEqual(take.read_bytes(), expected[winners[0]])
                        self.assertEqual(sorted(p.name for p in take.parent.iterdir()), [take.name] if winners else [])
                        if when == "before_writer":
                            self.assertEqual(winners, [a])

    def test_a_file_saved_over_the_name_during_an_import_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.wav"
            sf.write(src, tones(44100, [440], 1.0), 44100, subtype="FLOAT")
            for fails in (False, True):
                out = Path(tmp) / f"take_{fails}.wav"

                def launch(command, open_child=resampling.open_child, **options):
                    if "f32le" in command:
                        out.write_bytes(b"another take")
                        if fails:
                            raise RuntimeError("conversion failed")
                    return open_child(command, **options)

                with self.subTest(fails=fails), patch.object(resampling, "open_child", launch):
                    with self.assertRaises(RuntimeError):
                        resampling.decode_48k(src, out)
                    self.assertEqual(out.read_bytes(), b"another take")
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()),
                             ["src.wav", "take_False.wav", "take_True.wav"])

    def test_an_import_past_four_gigabytes_gets_a_header_that_holds_its_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.wav"
            sf.write(src, tones(44100, [440], 1.0), 44100, subtype="FLOAT")
            commands = []

            def launch(command, open_child=resampling.open_child, **options):
                commands.append(command)
                return open_child(command, **options)

            with patch.object(resampling, "open_child", launch):
                resampling.decode_48k(src, Path(tmp) / "take.wav")
            writer = next(c for c in commands if "f32le" in c)
            self.assertEqual(writer[writer.index("-rf64") + 1], "auto")

    def test_a_published_import_leaves_the_next_ones_reservation_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.wav"
            sf.write(src, tones(44100, [440], 1.0), 44100, subtype="FLOAT")
            reserved = []

            def publish(part, destination, real=resampling._publish):
                real(part, destination)
                part.write_bytes(b"next import")
                reserved.append(part)

            with patch.object(resampling, "_publish", publish):
                resampling.decode_48k(src, Path(tmp) / "take.wav")
            self.assertTrue(reserved[0].exists())

    def test_an_import_never_removes_anything_at_its_destination_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.wav"
            sf.write(src, tones(44100, [440], 1.0), 44100, subtype="FLOAT")
            out, removed, real = Path(tmp) / "take.wav", [], Path.unlink

            def unlink(path, missing_ok=False):
                removed.append(path.name)
                real(path, missing_ok=missing_ok)

            with patch.object(Path, "unlink", unlink):
                resampling.decode_48k(src, out)
            self.assertNotIn(out.name, removed)

    def test_a_drive_without_hard_links_still_imports_and_never_writes_over(self):
        if os.name == "nt":
            self.skipTest("Windows renames without replacing")
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src.wav", Path(tmp) / "take.wav"
            sf.write(src, tones(44100, [440], 1.0), 44100, subtype="FLOAT")

            def names():
                return sorted(p.name for p in Path(tmp).iterdir())

            def no_links(code):
                return patch.object(os, "link", side_effect=OSError(code, os.strerror(code)))

            for code in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
                with self.subTest(code=code), no_links(code):
                    self.assertEqual(resampling.decode_48k(src, out), 48000)
                    self.assertEqual((sf.info(out).frames, names()), (48000, ["src.wav", "take.wav"]))
                out.unlink()

            def taken(*_):
                out.write_bytes(b"theirs")
                raise OSError(errno.EPERM, "Operation not permitted")

            with patch.object(os, "link", side_effect=taken):
                with self.assertRaisesRegex(RuntimeError, "saved by someone else"):
                    resampling.decode_48k(src, out)
            self.assertEqual((out.read_bytes(), names()), (b"theirs", ["src.wav", "take.wav"]))
            out.unlink()
            with no_links(errno.ENOSPC), self.assertRaisesRegex(RuntimeError, "Cannot save"):
                resampling.decode_48k(src, out)
            self.assertEqual(names(), ["src.wav"])
            # A file is never removed by name, since another program may have saved its own there.
            with no_links(errno.EPERM), patch.object(shutil, "copyfileobj", side_effect=OSError(errno.EIO, "I/O error")):
                with self.assertRaisesRegex(RuntimeError, "Part of it may be left there"):
                    resampling.decode_48k(src, out)
            self.assertEqual(names(), ["src.wav", "take.wav"])

    def test_a_save_over_a_just_taken_name_is_left_alone(self):
        if os.name == "nt":
            self.skipTest("Windows renames without replacing")
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src.wav", Path(tmp) / "take.wav"
            sf.write(src, tones(44100, [440], 1.0), 44100, subtype="FLOAT")
            claim, broken = os.open, OSError(errno.EIO, "I/O error")

            def claimed_then_replaced(path, flags, *args):
                fd = claim(path, flags, *args)
                if Path(path) == out and flags & os.O_EXCL:
                    theirs = Path(tmp) / "theirs.wav"
                    theirs.write_bytes(b"theirs")
                    os.rename(theirs, out)  # as a program that saves through a temporary file does
                return fd

            def check(message):
                with self.assertRaisesRegex(RuntimeError, message):
                    resampling.decode_48k(src, out)
                self.assertEqual(out.read_bytes(), b"theirs")
                self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["src.wav", "take.wav"])
                out.unlink()

            with patch.object(os, "link", side_effect=OSError(errno.EPERM, "no links")), \
                    patch.object(os, "open", claimed_then_replaced):
                with self.subTest("saved meanwhile"):
                    check("saved by someone else")
                out.unlink(missing_ok=True)
                with self.subTest("and then the import fails"), patch.object(shutil, "copyfileobj", side_effect=broken), \
                        patch.object(os, "replace", side_effect=broken):
                    check("Cannot save")

    def test_a_long_take_name_still_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.wav"
            sf.write(src, tones(44100, [440], 1.0), 44100, subtype="FLOAT")
            out = Path(tmp) / ("n" * 246 + ".wav")
            resampling.decode_48k(src, out)
            self.assertTrue(out.stat().st_size)

    def test_a_source_with_large_tags_still_imports(self):
        # ffmpeg cannot size a header block past 32 KB when it writes to a pipe.
        with tempfile.TemporaryDirectory() as tmp:
            plain, src, out = Path(tmp) / "plain.wav", Path(tmp) / "tagged.flac", Path(tmp) / "take.wav"
            sf.write(plain, tones(44100, [440], 1.0), 44100, subtype="PCM_16")
            meta = Path(tmp) / "meta.txt"
            meta.write_text(";FFMETADATA1\ncomment=" + "x" * 200_000 + "\n", encoding="utf-8")
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(plain), "-i", str(meta),
                            "-map_metadata", "1", str(src)], check=True)
            self.assertEqual(resampling.decode_48k(src, out), 48000)
            self.assertEqual(sf.info(out).frames, 48000)

    def test_failed_import_leaves_no_file_and_never_touches_an_existing_one(self):
        x = np.random.default_rng(13).standard_normal((44100 * 10, 2)).astype(np.float32) * 0.1
        with tempfile.TemporaryDirectory() as tmp:
            for name, fmt in (("src.wav", "WAV"), ("src.flac", "FLAC")):
                src = Path(tmp) / name
                sf.write(src, x, 44100, format=fmt)
                out = Path(tmp) / f"take_{fmt}.wav"
                calls, writers = [], []

                def failing(self, block, push=resampling.Converter.push):
                    calls.append(len(block))
                    if len(calls) == 6:
                        raise RuntimeError("conversion failed")
                    return push(self, block)

                def launch(command, open_child=resampling.open_child, **options):
                    if "f32le" in command:
                        writers.append(command)
                    return open_child(command, **options)

                with self.subTest(fmt=fmt), patch.object(resampling.Converter, "push", failing), \
                        patch.object(resampling, "open_child", launch):
                    with self.assertRaises(RuntimeError):
                        resampling.decode_48k(src, out, 2)
                    self.assertEqual(len(calls), 6)
                    self.assertEqual(len(writers), 1)
                    self.assertFalse(out.exists())
            existing = Path(tmp) / "existing.wav"
            existing.write_bytes(b"keep")
            with self.assertRaises(RuntimeError):
                resampling.decode_48k(Path(tmp) / "src.flac", existing, 2)
            self.assertEqual(existing.read_bytes(), b"keep")
            with self.assertRaises(subprocess.TimeoutExpired):
                resampling.decode_48k(Path(tmp) / "src.flac", Path(tmp) / "late.wav", 2, timeout=0.001)
            self.assertFalse((Path(tmp) / "late.wav").exists())

    def test_failed_import_closes_its_writer_and_raises_the_original_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.wav"
            sf.write(src, np.zeros((44100, 2), dtype=np.float32), 44100, subtype="FLOAT")
            for frames, error in ((8, RuntimeError("conversion failed")), (resampling.READ_FRAMES, KeyboardInterrupt())):
                out = Path(tmp) / f"take_{frames}.wav"
                writers = []

                def launch(command, open_child=resampling.open_child, **options):
                    child = open_child(command, **options)
                    if "f32le" in command:
                        writers.append(child)
                    return child

                def failing(*args):
                    yield np.full((frames, 2), 0.25)
                    raise error

                with self.subTest(frames=frames, error=type(error).__name__), \
                        patch.object(resampling, "open_child", launch), patch.object(resampling, "convert_blocks", failing):
                    with self.assertRaises(type(error)) as raised:
                        resampling.decode_48k(src, out, 2)
                    self.assertIs(raised.exception, error)
                    self.assertEqual(len(writers), 1)
                    self.assertIsNotNone(writers[0].returncode)
                    self.assertTrue(writers[0].stdin.closed)
                    self.assertFalse(out.exists())


class DecoderOptionTests(unittest.TestCase):
    def test_ffmpeg_options_apply_to_a_plain_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "plain.wav", Path(tmp) / "half.wav"
            sf.write(src, tones(48000, [440], 1.0), 48000, subtype="FLOAT")
            self.assertEqual(resampling.decode_48k(src, out, select=("-t", "0.5")), S // 2)


class CompareDecodeTests(unittest.TestCase):
    def test_reference_decode_is_flat_and_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ref.wav"
            sf.write(path, tones(44100, [19900], 2.0), 44100, subtype="FLOAT")
            y = compare.decode(path, 0.0, None)
        gain, _, residual = fit(y[:, 0], 19900)
        self.assertLess(abs(gain), 1e-3)
        self.assertLess(worst_dbfs(residual), -130)


if __name__ == "__main__":
    unittest.main()
