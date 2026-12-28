"""Regression tests for the render cache key and the pedalboard version."""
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
import versions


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


class CacheKeyTests(SongCase):
    def test_named_effect_dependencies_follow_binary_replacements(self):
        import perform

        hall = self.root / "Dragonfly" / "version" / "DragonflyHall.vst3"
        hall.parent.mkdir(parents=True)
        valhalla = self.root / "ValhallaSupermassive.vst3"
        with patch.object(perform, "D", self.root), patch.object(perform, "fx", valhalla):
            for binary in (hall, valhalla):
                with self.subTest(name=binary.stem):
                    track = dict(fx=[dict(vst=binary.stem, params={})])
                    # Missing effects are reported by the host at render time.
                    self.assertEqual(daw._raw_dependencies(track), {})
                    binary.write_bytes(b"first")
                    before = daw._raw_dependencies(track)
                    self.assertEqual(before, {str(binary): project.file_sha256(binary)})
                    binary.write_bytes(b"other")
                    self.assertNotEqual(before, daw._raw_dependencies(track))

    def setUp(self):
        super().setUp()
        doc = midi_ops.MidiDocument(960, 120, (4, 4), [midi_ops.Note(0, 1, 69, 100)], [])
        midi_ops.write_midi(doc, self.root / "b.mid")
        self.song = project.default_song("cache", bars=2)
        self.song["master"].update(ceiling_db=None, tail_pad_s=0)
        self.song["tracks"].clear()
        self.song["tracks"]["p"] = dict(
            id="p", kind="midi", source="b.mid", engine=dict(type="synth"),
            fx=[dict(fx="Reverb", room_size=0.5)],
        )
        project.save_song(self.root, self.song)

    def key(self):
        return daw._track_cache_key(
            self.root, self.song["tracks"]["p"], 120.0, daw.S * 4, 0, daw.S * 4, bar_s=2.0, dependencies={}
        )

    def test_key_changes_with_pedalboard_version(self):
        before = self.key()
        self.assertEqual(before, self.key())
        with patch.object(daw.classic_fx, "source_hash", lambda: "another build"):
            self.assertNotEqual(before, self.key())

    def test_key_changes_with_the_numeric_libraries(self):
        daw.sf.write(self.root / "take.wav", daw.np.zeros(4410), 44100)
        take = dict(id="t", kind="stem", source="take.wav")

        def key():
            return daw._track_cache_key(self.root, take, 120.0, daw.S, 0, daw.S)

        before, engine = key(), versions._engine()
        for library in (daw.np, daw.scipy):
            with self.subTest(library=library.__name__), patch.object(library, "__version__", "999.0.0"):
                self.assertNotEqual(before, key())
                self.assertNotEqual(engine, versions._engine())

    def test_upgrade_invalidates_rendered_stems(self):
        self.assertEqual(self.render()["cached_tracks"], [])
        self.assertEqual(self.render()["cached_tracks"], ["p"])
        with patch.object(daw.classic_fx, "source_hash", lambda: "another build"):
            self.assertEqual(self.render()["cached_tracks"], [])

    def test_hosted_engines_track_the_plugin_host(self):
        fake = self.root / "fake.vst3"
        fake.write_bytes(b"fixture")
        engines = (
            dict(type="vst3", path=str(fake)),
            dict(type="paw", name="Wren"),
            dict(type="guitar"),
        )
        for engine in engines:
            with self.subTest(engine=engine["type"]):
                track = dict(id="v", kind="midi", source="b.mid", engine=engine)
                args = (self.root, track, 120.0, daw.S * 4, 0, daw.S * 4)
                before = daw._track_cache_key(*args, bar_s=2.0, dependencies={})
                with patch.object(daw.plugin_host, "source_hash", lambda: "another host"):
                    self.assertNotEqual(before, daw._track_cache_key(*args, bar_s=2.0, dependencies={}))

    def test_engines_without_a_pedalboard_plug_in_do_not_churn(self):
        tracks = (
            dict(id="v", kind="midi", source="b.mid", engine=dict(type="synth")),
            dict(id="v", kind="midi", source="b.mid", engine=dict(type="sfz", path=str(self.root / "bank.sfz"))),
            dict(id="v", kind="stem", source="b.mid", engine=None),
        )
        for track in tracks:
            with self.subTest(track=track["kind"]):
                args = (self.root, track, 120.0, daw.S * 4, 0, daw.S * 4)
                before = daw._track_cache_key(*args, bar_s=2.0, dependencies={})
                with patch.object(daw.classic_fx, "source_hash", lambda: "another build"):
                    self.assertEqual(before, daw._track_cache_key(*args, bar_s=2.0, dependencies={}))

    def test_stem_cached_by_an_older_engine_is_not_reused(self):
        with patch.object(daw, "ENGINE_CACHE_EPOCH", daw.ENGINE_CACHE_EPOCH - 1):
            self.assertEqual(self.render()["cached_tracks"], [])
            self.assertEqual(self.render()["cached_tracks"], ["p"])
        receipt = self.render()
        self.assertEqual(receipt["cached_tracks"], [])
        self.assertEqual(receipt["rendered_tracks"], ["p"])

    def mirror(self):
        """A scratch copy of the engine folder, so sources can be edited safely."""
        import shutil

        mirror = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, mirror, True)
        for path in Path(daw.__file__).resolve().parent.glob("*.py"):
            shutil.copy2(path, mirror / path.name)
        return mirror

    def test_engine_source_change_invalidates_cached_stem(self):
        mirror = self.mirror()
        with patch.object(daw, "_ENGINE_SOURCE_DIR", mirror):
            self.assertEqual(self.render()["cached_tracks"], [])
            self.assertEqual(self.render()["cached_tracks"], ["p"])
            changed = mirror / "daw.py"
            changed.write_bytes(changed.read_bytes() + b"\n_EDITED_MARKER = 1\n")
            receipt = self.render()
        self.assertEqual(receipt["cached_tracks"], [])
        self.assertEqual(receipt["rendered_tracks"], ["p"])

    def test_comment_only_edit_keeps_the_cached_stem(self):
        mirror = self.mirror()
        with patch.object(daw, "_ENGINE_SOURCE_DIR", mirror):
            self.assertEqual(self.render()["cached_tracks"], [])
            self.assertEqual(self.render()["cached_tracks"], ["p"])
            commented = mirror / "daw.py"
            commented.write_bytes(commented.read_bytes() + b"\n# a comment, no behaviour change\n")
            receipt = self.render()
        self.assertEqual(receipt["cached_tracks"], ["p"])
        self.assertEqual(receipt["rendered_tracks"], [])

    def test_child_process_modules_are_covered(self):
        names = {p.name for p in daw._engine_source_files()}
        # Spawned by perform.py as a child process; nothing imports it.
        self.assertIn("fx_host.py", names)
        self.assertIn("vst_host.py", names)

    def test_editing_a_child_process_module_invalidates_cached_stem(self):
        mirror = self.mirror()
        with patch.object(daw, "_ENGINE_SOURCE_DIR", mirror):
            self.assertEqual(self.render()["cached_tracks"], [])
            self.assertEqual(self.render()["cached_tracks"], ["p"])
            host = mirror / "fx_host.py"
            host.write_bytes(host.read_bytes() + b"\n_HOST_MARKER = 1\n")
            receipt = self.render()
        self.assertEqual(receipt["cached_tracks"], [])
        self.assertEqual(receipt["rendered_tracks"], ["p"])

    def test_every_import_form_is_followed(self):
        mirror = self.mirror()
        (mirror / "pkg").mkdir()
        (mirror / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (mirror / "pkg" / "inner.py").write_text("Y = 1\n", encoding="utf-8")
        for name in ("zz_alpha.py", "zz_beta.py", "zz_gamma.py", "zz_delta.py"):
            (mirror / name).write_text("X = 1\n", encoding="utf-8")
        probe = mirror / "daw.py"
        probe.write_bytes(
            probe.read_bytes()
            + b"\nimport zz_alpha, zz_beta\n"
            + b"from pkg.inner import Y\n"
            + b"from . import zz_gamma\n"
            + b"import importlib\n"
            + b"_DYN = importlib.import_module('zz_delta')\n"
        )
        with patch.object(daw, "_ENGINE_SOURCE_DIR", mirror):
            names = {p.name for p in daw._engine_source_files()}
        for expected in ("zz_alpha.py", "zz_beta.py", "zz_gamma.py", "zz_delta.py", "inner.py"):
            self.assertIn(expected, names)

    def test_unreadable_module_is_not_hashed_as_a_constant(self):
        mirror = self.mirror()
        real_read = Path.read_bytes

        def denying(self):
            if self.name == "compare.py":
                raise PermissionError(str(self))
            return real_read(self)

        target = mirror / "compare.py"
        pristine = target.read_bytes()
        with patch.object(daw, "_ENGINE_SOURCE_DIR", mirror):
            target.write_bytes(pristine + b"\n_X = 1\n")
            readable = daw._engine_source_hash()
            with patch.object(Path, "read_bytes", denying):
                target.write_bytes(pristine + b"\n_X = 2\n")
                denied = daw._engine_source_hash()
                target.write_bytes(pristine + b"\n_X = 3\n")
                denied_after = daw._engine_source_hash()
            restored = daw._engine_source_hash()
        self.assertNotEqual(readable, denied)
        self.assertNotEqual(denied, denied_after)
        self.assertNotEqual(denied_after, restored)

    def test_replaced_module_is_seen_despite_a_preserved_mtime(self):
        mirror = self.mirror()
        with patch.object(daw, "_ENGINE_SOURCE_DIR", mirror):
            target = mirror / "compare.py"
            data = target.read_bytes()
            first = daw._engine_source_hash()
            st = target.stat()
            swap = mirror / "compare.swap"
            # Same size, different content, and the mtime is put back afterwards.
            swap.write_bytes(data.replace(b"import", b"imporT", 1))
            os.replace(swap, target)
            os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
            second = daw._engine_source_hash()
        self.assertEqual(st.st_size, target.stat().st_size)
        self.assertNotEqual(first, second)

    def probe_module(self, mirror, body):
        """A synthetic module the mirrored daw.py imports, so edits are isolated."""
        (mirror / "zz_behaviour.py").write_text(body, encoding="utf-8")
        entry = mirror / "daw.py"
        if b"import zz_behaviour" not in entry.read_bytes():
            entry.write_bytes(entry.read_bytes() + b"\nimport zz_behaviour\n")

    def test_digest_is_identical_across_hash_seeds(self):
        import subprocess as sp

        folder = str(Path(daw.__file__).resolve().parent)
        code = f"import sys; sys.path.insert(0, {folder!r}); import daw; print(daw._engine_source_hash())"
        digests = []
        for seed in ("1", "2", "12345"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            cp = sp.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env)
            self.assertEqual(cp.returncode, 0, cp.stderr)
            digests.append(cp.stdout.strip())
        self.assertEqual(len(set(digests)), 1, digests)

    def test_reformatting_alone_does_not_move_the_digest(self):
        mirror = self.mirror()
        with patch.object(daw, "_ENGINE_SOURCE_DIR", mirror):
            self.probe_module(mirror, "CONST = 1\n\n\ndef f(a=2):\n    return helper(a)\n\n\ndef helper(a):\n    return a\n")
            before = daw._engine_source_hash()
            self.probe_module(
                mirror,
                "CONST=1\n\n\n\ndef f( a = 2 ):\n\n\n    return helper( a )\n\n\ndef helper(a):\n    return a\n",
            )
            after = daw._engine_source_hash()
        self.assertEqual(before, after)

    def test_behaviour_changes_move_the_digest(self):
        mirror = self.mirror()
        base = "CONST = 1\n\n\ndef f(a=2):\n    return helper(a)\n\n\ndef helper(a):\n    return a\n"
        variants = {
            "constant": base.replace("CONST = 1", "CONST = 2"),
            "default": base.replace("a=2", "a=3"),
            "call": base.replace("helper(a)", "helper(0)"),
        }
        with patch.object(daw, "_ENGINE_SOURCE_DIR", mirror):
            self.probe_module(mirror, base)
            before = daw._engine_source_hash()
            for what, body in variants.items():
                with self.subTest(change=what):
                    self.probe_module(mirror, body)
                    self.assertNotEqual(before, daw._engine_source_hash())

    def test_subpackage_edit_is_seen_by_the_memo(self):
        mirror = self.mirror()
        (mirror / "pkg").mkdir()
        (mirror / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        inner = mirror / "pkg" / "inner.py"
        inner.write_text("Y = 1\n", encoding="utf-8")
        entry = mirror / "daw.py"
        entry.write_bytes(entry.read_bytes() + b"\nfrom pkg.inner import Y\n")
        with patch.object(daw, "_ENGINE_SOURCE_DIR", mirror):
            before = daw._engine_source_hash()
            inner.write_text("Y = 2\n", encoding="utf-8")
            after = daw._engine_source_hash()
        self.assertNotEqual(before, after)

    def test_module_spawned_from_a_subfolder_is_walked(self):
        mirror = self.mirror()
        (mirror / "sub").mkdir()
        (mirror / "sub" / "host.py").write_text("X = 1\n", encoding="utf-8")
        entry = mirror / "daw.py"
        entry.write_bytes(entry.read_bytes() + b"\n_CMD = ['python', 'sub/host.py']\n")
        with patch.object(daw, "_ENGINE_SOURCE_DIR", mirror):
            names = {p.name for p in daw._engine_source_files()}
        self.assertIn("host.py", names)

    def test_fingerprint_covers_the_stem_producing_modules(self):
        names = {p.name for p in daw._engine_source_files()}
        for expected in ("daw.py", "midi_ops.py", "vst_host.py", "perform.py", "rack.py",
                         "guitar.py", "plugin_paths.py", "project.py"):
            self.assertIn(expected, names)


if __name__ == "__main__":
    unittest.main()
