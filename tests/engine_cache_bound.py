"""Regression tests for a bounded .paw_cache render cache."""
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


class CacheBoundTests(SongCase):
    def setUp(self):
        super().setUp()
        import time

        self.cache = self.root / ".paw_cache"
        self.cache.mkdir()
        self.now = time.time()

    def put(self, name, size, age_s):
        path = self.cache / name
        daw._write_wav_atomic(path, np.zeros((size // 8, 2), dtype=np.float32), cache=True)
        os.utime(path, (self.now - age_s, self.now - age_s))
        return path

    def test_prune_drops_only_cold_unreferenced_stems(self):
        live = self.put("a_1111111111111111.wav", 400, 3 * 86400)
        stale = self.put("b_2222222222222222.wav", 400, 3 * 86400)
        recent = self.put("c_3333333333333333.wav", 400, 5)
        removed = daw._prune_track_cache(self.cache, keep={live.name}, max_bytes=500, min_age_s=3600.0)
        self.assertEqual(removed, [stale.name])
        self.assertTrue(live.is_file())
        self.assertTrue(recent.is_file())

    def test_prune_never_touches_files_a_render_may_need(self):
        live = self.put("a_1111111111111111.wav", 400, 3 * 86400)
        recent = self.put("c_3333333333333333.wav", 400, 5)
        self.assertEqual(daw._prune_track_cache(self.cache, keep={live.name}, max_bytes=1, min_age_s=3600.0), [])
        self.assertTrue(live.is_file())
        self.assertTrue(recent.is_file())

    def test_prune_is_a_no_op_below_the_bound(self):
        self.put("b_2222222222222222.wav", 100, 3 * 86400)
        self.assertEqual(daw._prune_track_cache(self.cache, keep=set(), max_bytes=10 ** 6), [])
        self.assertTrue((self.cache / "b_2222222222222222.wav").is_file())

    def test_prune_deletes_only_files_the_engine_wrote(self):
        engine = self.put("b_2222222222222222.wav", 400, 3 * 86400)
        for name in ("take.wav", "d_4444444444444444.wav"):
            sf.write(self.cache / name, np.zeros((400, 2)), daw.S, subtype="FLOAT")
            os.utime(self.cache / name, (self.now - 3 * 86400,) * 2)
        source = self.put("e_5555555555555555.wav", 400, 3 * 86400)
        removed = daw._prune_track_cache(self.cache, keep=set(), max_bytes=1, sources=(source,))
        self.assertEqual(removed, [engine.name])
        self.assertEqual(sorted(p.name for p in self.cache.iterdir()),
                         ["d_4444444444444444.wav", "e_5555555555555555.wav", "take.wav"])

    def test_prune_passes_over_a_file_another_render_removed(self):
        gone = self.put("b_2222222222222222.wav", 400, 3 * 86400)
        stale = self.put("c_3333333333333333.wav", 400, 2 * 86400)
        source = self.root / "take.wav"
        source.write_bytes(b"take")
        real = daw._is_cache_entry

        def removed_after_the_check(path):
            ours = real(path)
            if path.name == gone.name:
                path.unlink()
            return ours

        with patch.object(daw, "_is_cache_entry", removed_after_the_check):
            removed = daw._prune_track_cache(self.cache, keep=set(), max_bytes=1, sources=(source,))
        self.assertEqual(removed, [stale.name])

    def test_a_converted_source_pruned_while_it_is_read_still_loads(self):
        take = self.root / "take.wav"
        sf.write(take, 0.1 * np.sin(np.arange(44100) * 0.05), 44100)
        first = daw._load_audio_stereo_48k(take, self.cache)
        real = sf.read

        def removed_after_the_read(path, **kw):
            data = real(path, **kw)
            os.unlink(path)
            return data

        with patch.object(daw.sf, "read", removed_after_the_read):
            np.testing.assert_array_equal(daw._load_audio_stereo_48k(take, self.cache), first)

    def test_prune_keeps_a_file_written_again_after_the_scan(self):
        stale = self.put("b_2222222222222222.wav", 400, 3 * 86400)
        real = daw._is_cache_entry

        def written_again(path):
            ours = real(path)
            os.utime(path)
            return ours

        with patch.object(daw, "_is_cache_entry", written_again):
            self.assertEqual(daw._prune_track_cache(self.cache, keep=set(), max_bytes=1), [])
        self.assertTrue(stale.is_file())

    def test_a_render_keeps_the_reference_it_still_has_to_read(self):
        root = self.root / "song"
        project.init_song(root, bars=1)
        cache = root / ".paw_cache"
        cache.mkdir(exist_ok=True)
        daw._write_wav_atomic(cache / "ref.wav", np.full((daw.S, 2), 0.25, np.float32), cache=True)
        os.utime(cache / "ref.wav", (self.now - 3 * 86400,) * 2)
        sf.write(root / "takes/a.wav", 0.1 * np.sin(np.arange(daw.S) * 0.05), daw.S)
        project.add_track(root, "a", "stem", "takes/a.wav")
        song = project.load_song(root)
        song["master"]["reference"] = {"path": ".paw_cache/ref.wav", "amount": 1.0, "match": ["rms"]}
        project.save_song(root, song)
        real = daw._prune_track_cache
        with patch.object(daw, "_prune_track_cache", lambda folder, keep, **kw: real(folder, keep, max_bytes=1, **kw)):
            daw.render_song(root, encode_flac=False, measure_loudness=False)
        self.assertTrue((cache / "ref.wav").is_file())

    def test_the_fingerprint_keeps_constants_apart(self):
        self.assertNotEqual(daw._source_digest(b"a, b = 1, 23", "m"), daw._source_digest(b"a, b = 12, 3", "m"))

    def test_a_render_marks_what_it_caches_and_leaves_a_source_kept_in_the_cache(self):
        root = self.root / "song"
        project.init_song(root, bars=2)
        cache = root / ".paw_cache"
        take = cache / "take.wav"
        cache.mkdir(exist_ok=True)
        sf.write(take, 0.1 * np.sin(np.arange(44100) * 0.05), 44100)
        os.utime(take, (self.now - 3 * 86400,) * 2)
        project.add_track(root, "a", "stem", ".paw_cache/take.wav")
        daw.render_song(root, encode_flac=False, measure_loudness=False)
        written = [p for p in cache.glob("*.wav") if p != take]
        self.assertEqual(sorted(p.name.split("_")[0] for p in written), ["a", "source48"])
        for path in written:
            os.utime(path, (self.now - 3 * 86400,) * 2)
        daw._prune_track_cache(cache, keep=set(), max_bytes=1)
        self.assertEqual(list(cache.glob("*.wav")), [take])

    def test_render_prunes_with_its_own_files_protected(self):
        doc = midi_ops.MidiDocument(960, 120, (4, 4), [midi_ops.Note(0, 1, 69, 100)], [])
        midi_ops.write_midi(doc, self.root / "b.mid")
        song = project.default_song("bound", bars=2)
        song["master"].update(ceiling_db=None, tail_pad_s=0)
        song["tracks"].clear()
        song["tracks"]["p"] = dict(id="p", kind="midi", source="b.mid", engine=dict(type="synth"))
        project.save_song(self.root, song)
        seen: list[tuple] = []

        def spy(cache_dir, keep, **kw):
            seen.append((Path(cache_dir), set(keep)))
            return []

        with patch.object(daw, "_prune_track_cache", spy):
            receipt = self.render()
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0], self.cache)
        self.assertEqual(seen[0][1], set(receipt["raw_files"].values()))


if __name__ == "__main__":
    unittest.main()
