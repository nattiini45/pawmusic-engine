"""Regression tests for a bounded .paw_cache render cache."""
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


class CacheBoundTests(SongCase):
    def setUp(self):
        super().setUp()
        import time

        self.cache = self.root / ".paw_cache"
        self.cache.mkdir()
        self.now = time.time()

    def put(self, name, size, age_s):
        path = self.cache / name
        path.write_bytes(b"\0" * size)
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
