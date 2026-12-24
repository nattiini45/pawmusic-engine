"""No native plug-ins are loaded. Fixtures are inert files, including in the host checks."""
from pathlib import Path
import json
import os
import plistlib
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import daw
import perform
import plugin_paths
import project
import vst_host


class Trust(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.good = self.root / "VST"
        self.bad = self.root / "VST-other"
        for folder in (self.good, self.bad):
            folder.mkdir()
            for item in ("bank.sfz", "instrument.VST3", "wrong.dll"):
                (folder / item).write_text("inert", encoding="utf-8")
        env = patch.dict(os.environ, {plugin_paths.SETTING: json.dumps([str(self.good)])})
        env.start()
        self.addCleanup(env.stop)

    def test_file_policy(self):
        for kind, leaf in (("sfz", "bank.sfz"), ("vst3", "instrument.VST3")):
            path = self.good / leaf
            self.assertEqual(plugin_paths.trusted_file(path, kind), path.resolve())
            for value in (leaf, self.bad / leaf, self.good / ".." / self.bad.name / leaf,
                          self.good / "wrong.dll", r"\\server\share\x.sfz", r"C:example.sfz", r"\\?\C:\x.vst3"):
                with self.assertRaises((ValueError, OSError)):
                    plugin_paths.trusted_file(value, kind)
            if os.name == 'nt':
                self.assertEqual(plugin_paths.trusted_file(str(path).swapcase(), kind), path.resolve())
                with self.assertRaises(ValueError):
                    plugin_paths.trusted_file(str(path) + ':suffix.' + kind, kind)
            else:
                link = self.good / ('link.' + kind)
                link.symlink_to(self.bad / leaf)
                with self.assertRaises(ValueError):
                    plugin_paths.trusted_file(link, kind)
        with patch.dict(os.environ, {plugin_paths.SETTING: "[]"}), self.assertRaisesRegex(ValueError, plugin_paths.SETTING):
            plugin_paths.trusted_file(self.good / "bank.sfz", "sfz")

    def test_edit_and_preexisting_engine(self):
        project.init_song(self.root / "song", bars=1)
        root = self.root / "song"
        (root / "midi" / "notes.mid").write_bytes(b"fixture")
        project.add_track(root, "piano", "midi", "midi/notes.mid")
        for kind, leaf in (("sfz", "bank.sfz"), ("vst3", "instrument.VST3")):
            engine = {"type": kind, "path": str(self.bad / leaf)}
            with self.assertRaises(ValueError):
                project.update_track(root, "piano", engine=engine)
            with self.assertRaises(ValueError):
                project.add_track(root, "extra", "midi", "midi/notes.mid", engine=engine)
            track = dict(project.load_song(root)["tracks"]["piano"], engine=engine)
            with self.assertRaises(ValueError):
                daw._raw_dependencies(track)
            for mode in ("in-process", "process"):
                with self.assertRaisesRegex(ValueError, "trusted"):
                    daw._render_raw_track(root, track, 120, 2, 128, 0, 128, vst_host_mode=mode)
        with patch("pedalboard.load_plugin") as load, patch.object(vst_host.sp, "Popen") as child:
            with self.assertRaises(ValueError):
                vst_host.run_vst3_track(engine, [], .1)
            with self.assertRaises(ValueError):
                vst_host._render_plugin(engine)
            with self.assertRaises(ValueError):
                perform.plugin_path({"vst_path": engine["path"]})
            load.assert_not_called()
            child.assert_not_called()


    def test_a_plugin_not_installed_yet_or_named_from_the_working_folder_is_saved(self):
        project.init_song(self.root / "song", bars=1)
        song = self.root / "song"
        (song / "midi" / "notes.mid").write_bytes(b"fixture")
        previous = os.getcwd()
        self.addCleanup(os.chdir, previous)
        os.chdir(self.good)
        for kind, leaf in (("sfz", "bank.sfz"), ("vst3", "instrument.VST3")):
            for name, value in (("later", str(self.good / ("Later" + Path(leaf).suffix))), ("near", leaf)):
                engine = {"type": kind, "path": value}
                project.add_track(song, f"{name}-{kind}", "midi", "midi/notes.mid", engine=engine)
                project.update_track(song, f"{name}-{kind}", engine=engine)
                self.assertEqual(project.load_song(song)["tracks"][f"{name}-{kind}"]["engine"]["path"], value)
            # The check when it loads is unchanged.
            self.assertEqual(plugin_paths.checked_engine({"type": kind, "path": leaf})["path"],
                             str((self.good / leaf).resolve()))
            with self.assertRaises(FileNotFoundError):
                daw._raw_dependencies(project.load_song(song)["tracks"][f"later-{kind}"])
        os.chdir(self.bad)
        with self.assertRaisesRegex(ValueError, "trusted"):
            daw._raw_dependencies(project.load_song(song)["tracks"]["near-sfz"])
        with self.assertRaisesRegex(ValueError, "trusted"):
            project.add_track(song, "outside", "midi", "midi/notes.mid", engine={"type": "sfz", "path": "bank.sfz"})
        with self.assertRaisesRegex(ValueError, "Saved plug-in sound"):
            project.add_track(song, "damaged", "midi", "midi/notes.mid",
                              engine={"type": "vst3", "path": str(self.good / "Later.vst3"), "state": {}})

    def test_mac_vst3_bundles(self):
        def bundle(name, binary, plist=None):
            path = self.good / (name + ".vst3")
            (path / "Contents" / "MacOS").mkdir(parents=True)
            if binary:
                (path / "Contents" / "MacOS" / binary).write_bytes(b"inert module")
            if plist is not None:
                (path / "Contents" / "Info.plist").write_bytes(plistlib.dumps({"CFBundleExecutable": plist}))
            return path

        plain = bundle("Plain", "Plain")
        renamed = bundle("Renamed", "Engine", plist="Engine")
        broken = bundle("Broken", "Broken")
        (broken / "Contents" / "Info.plist").write_bytes(b"not a property list")
        (self.good / "outside").write_bytes(b"inert module")
        refused = {"no binary": bundle("Empty", None), "plist names nothing": bundle("Gone", "Gone", plist="Other"),
                   "plist names a path": bundle("Path", None, plist="../../../outside")}
        if os.name != "nt":
            refused["binary links outside"] = bundle("Linked", None)
            (refused["binary links outside"] / "Contents" / "MacOS" / "Linked").symlink_to(self.good / "outside")
        with patch.object(sys, "platform", "darwin"):
            for good, binary in ((plain, "Plain"), (renamed, "Engine"), (broken, "Broken")):
                with self.subTest(good.name):
                    self.assertEqual(plugin_paths.trusted_file(good, "vst3", bundle=True), good.resolve())
                    self.assertEqual(plugin_paths.bundle_payload(good.resolve()).name, binary)
                    self.assertEqual(len(plugin_paths.plugin_sha256(good)), 64)
            for case, value in refused.items():
                with self.subTest(case), self.assertRaises(ValueError):
                    plugin_paths.trusted_file(value, "vst3", bundle=True)

    def test_a_bundle_folder_that_cannot_be_listed_is_refused(self):
        if os.name == "nt" or os.geteuid() == 0:
            self.skipTest("needs a folder the user cannot list")
        bundle = self.good / "Locked.vst3"
        arch = bundle / "Contents" / plugin_paths._bundle_arch()
        arch.mkdir(parents=True)
        (arch / "Locked.so").write_bytes(b"inert module")
        hidden = bundle / "Contents" / "Resources"
        hidden.mkdir()
        hidden.chmod(0)
        self.addCleanup(hidden.chmod, 0o700)
        with self.assertRaises(ValueError):
            plugin_paths.bundle_payload(bundle.resolve())

    def test_vst3_bundle_folders(self):
        arch = plugin_paths._bundle_arch()
        leaf = ".vst3" if os.name == "nt" else ".so"

        def bundle(folder, name, payload=b"inert module"):
            path = folder / (name + ".vst3")
            (path / "Contents" / arch).mkdir(parents=True)
            if payload is not None:
                (path / "Contents" / arch / (name + leaf)).write_bytes(payload)
            return path

        good = bundle(self.good, "Synth")
        outside = bundle(self.bad, "Synth")
        self.assertEqual(plugin_paths.trusted_file(good, "vst3", bundle=True), good.resolve())
        self.assertEqual(plugin_paths.checked_engine({"type": "vst3", "path": str(good)})["path"], str(good.resolve()))
        self.assertEqual(perform.plugin_path({"vst_path": str(good)}), good.resolve())
        self.assertEqual(len(plugin_paths.plugin_sha256(good)), 64)
        empty = self.good / "Empty.vst3"
        empty.mkdir()
        bad = {
            "file-only caller": (good, False),
            "empty folder": (empty, True),
            "Contents only": (bundle(self.good, "Hollow", payload=None), True),
            "empty module": (bundle(self.good, "Zero", payload=b""), True),
            "untrusted sibling": (outside, True),
            "SFZ folder": (good, True),
        }
        if os.name != "nt":
            escaping = bundle(self.good, "Escape", payload=None)
            (escaping / "Contents" / arch / ("Escape" + leaf)).symlink_to(outside / "Contents" / arch / ("Synth" + leaf))
            resource = bundle(self.good, "Resource")
            (resource / "Contents" / "Resources").mkdir()
            (resource / "Contents" / "Resources" / "data").symlink_to(self.bad)
            broken = bundle(self.good, "Broken")
            (broken / "Contents" / "missing").symlink_to(self.good / "nowhere")
            linked = self.good / "Linked.vst3"
            linked.symlink_to(outside)
            bad.update({"module links outside": (escaping, True), "resource links outside": (resource, True),
                        "broken link": (broken, True), "bundle links outside": (linked, True)})
        for case, (value, flag) in bad.items():
            with self.subTest(case), self.assertRaises(ValueError):
                plugin_paths.trusted_file(value, "sfz" if case == "SFZ folder" else "vst3", bundle=flag)
        for case in ("empty folder", "module links outside" if os.name != "nt" else "empty module"):
            with self.subTest(case), self.assertRaises(ValueError):
                perform.plugin_path({"vst_path": str(bad[case][0])})


if __name__ == "__main__":
    unittest.main()
