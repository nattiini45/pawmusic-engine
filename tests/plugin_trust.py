"""No native plug-ins are loaded. Fixtures are inert files, including in the host checks."""
from pathlib import Path
import hashlib
import json
import os
import plistlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
import daw
import perform
import plugin_host
import plugin_paths
import project
import vst_host

HELPER = ROOT / "integrations/minimax-code/miniapp/node/pawmusic_helper.py"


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
        with patch("plugin_host.load_plugin") as load, patch.object(vst_host.sp, "Popen") as child:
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



class SamePlugin(unittest.TestCase):
    """Choosing the plug-in a track already plays keeps its saved sound and settings."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.good = self.root / "VST"
        self.good.mkdir()
        self.fake = self.good / "Fake.VST3"
        self.other = self.good / "Other.VST3"
        self.fake.write_text("inert", encoding="utf-8")
        self.other.write_text("inert other", encoding="utf-8")
        env = patch.dict(os.environ, {plugin_paths.SETTING: json.dumps([str(self.good)])})
        env.start()
        self.addCleanup(env.stop)
        self.song = self.root / "song"
        project.init_song(self.song, bars=1)
        (self.song / "midi" / "lead.mid").write_bytes(b"fixture")
        class_id = "0123456789ABCDEF" * 2
        self.saved = plugin_host._preset(class_id, b"comp one", b"")
        self.state = plugin_paths.make_state(self.saved, {"name": "Fake"}, {"gain_db": -6.0})
        self.new_state = plugin_paths.make_state(plugin_host._preset(class_id, b"comp two", b""), {"name": "Fake"})
        project.add_track(self.song, "lead", "midi", "midi/lead.mid", engine=self.engine())

    def engine(self, path=None):
        return {"type": "vst3", "path": str(path or self.fake), "params": {"gain_db": -6.0},
                "state": self.state, "param_ids": {"gain_db": 0}}

    def helper(self, cmd, args):
        request, result = self.root / "request.json", self.root / "result.json"
        result.unlink(missing_ok=True)
        request.write_text(json.dumps({"cmd": cmd, "result": str(result),
                                       "args": {"engine": str(ROOT), "song": str(self.song), **args}}),
                           encoding="utf-8")
        done = subprocess.run([sys.executable, "-B", str(HELPER), "--job", str(request)],
                              capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        answer = json.loads(result.read_text(encoding="utf-8"))
        self.assertTrue(answer["ok"], answer)
        return answer["data"]

    def assert_kept(self, before, path=None, tid="lead"):
        self.assertEqual((self.song / "song.json").read_bytes(), before)
        self.assertNotIn(b'"data"', (self.song / "song.json").read_bytes())
        engine = project.load_song(self.song)["tracks"][tid]["engine"]
        self.assertEqual(engine["state"]["sha256"], self.state["sha256"])
        self.assertEqual(engine["state"]["bytes"], self.state["bytes"])
        self.assertEqual(engine["params"], {"gain_db": -6.0})
        self.assertEqual(engine["param_ids"], {"gain_db": 0})
        self.assertEqual(engine["path"], str(path or self.fake))
        held = self.song / "patches" / (self.state["sha256"] + ".vstpreset")
        self.assertEqual(held.read_bytes(), self.saved)

    def test_the_same_plug_in_keeps_its_sound_and_settings_for_every_path_form(self):
        bundle = self.good / "Bundle.vst3"
        if sys.platform == "darwin":
            binary, inner = bundle / "Contents" / "MacOS" / "Bundle", bundle / "Contents" / "MacOS" / "Bundle.vst3"
        else:
            leaf = ".vst3" if os.name == "nt" else ".so"
            folder = bundle / "Contents" / plugin_paths._bundle_arch()
            binary = folder / ("Bundle" + leaf)
            inner = binary if leaf == ".vst3" else folder / "Bundle.vst3"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"inert module")
        if inner != binary:
            inner.write_bytes(b"inert module")
        relative = str(self.fake.relative_to(self.good))
        cases = [
            ("absolute", str(self.fake)),
            ("dots", str(self.good / "." / self.fake.name)),
            ("doubled", str(self.good) + ("\\" if os.name == "nt" else "//") + self.fake.name),
        ]
        if os.name == "nt":
            cases.append(("slashes", str(self.fake).replace("\\", "/")))
            cases.append(("case", str(self.fake).swapcase()))
        cases.append(("relative", relative))
        for name, value in cases:
            with self.subTest(path=name):
                before = (self.song / "song.json").read_bytes()
                previous = os.getcwd()
                if name == "relative":
                    os.chdir(self.good)
                try:
                    answer = self.helper("track_engine", {"track": "lead", "type": "vst3", "path": value})
                finally:
                    os.chdir(previous)
                self.assertTrue(answer["unchanged"], answer)
                state = answer["track"]["engine"]["state"]
                self.assertEqual(state["sha256"], self.state["sha256"])
                self.assertEqual(state["bytes"], self.state["bytes"])
                self.assertNotIn("data", state)
                self.assert_kept(before)
        for old, chosen in ((bundle, inner), (inner, bundle)):
            with self.subTest(old=str(old), chosen=str(chosen)):
                project.update_track(self.song, "lead", engine=self.engine(old))
                self.assertEqual(project.load_song(self.song)["tracks"]["lead"]["engine"]["path"], str(old))
                before = (self.song / "song.json").read_bytes()
                answer = self.helper("track_engine", {"track": "lead", "type": "vst3", "path": str(chosen)})
                self.assertTrue(answer["unchanged"], answer)
                self.assert_kept(before, old)

    def test_a_different_plug_in_starts_without_the_old_sound(self):
        answer = self.helper("track_engine", {"track": "lead", "type": "vst3", "path": str(self.other)})
        engine = project.load_song(self.song)["tracks"]["lead"]["engine"]
        self.assertNotIn("state", engine)
        self.assertEqual(engine["path"], str(self.other))
        self.assertEqual(engine["params"], {})
        self.assertFalse(answer["unchanged"])

    def test_the_command_line_keeps_it_and_a_request_with_its_own_sound_or_preset_counts(self):
        env = {**os.environ, plugin_paths.SETTING: json.dumps([str(self.good)])}

        def cli(engine):
            done = subprocess.run([sys.executable, "-B", str(ROOT / "Tools" / "project.py"), "update-track",
                                   str(self.song), "--id", "lead", "--engine-json", json.dumps(engine)],
                                  capture_output=True, text=True, timeout=300, env=env)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])

        before = (self.song / "song.json").read_bytes()
        cli({"type": "vst3", "path": str(self.fake)})
        self.assert_kept(before)
        cli({"type": "vst3", "path": str(self.fake), "params": {"gain_db": -3.0}, "param_ids": {"gain_db": 7}})
        engine = project.load_song(self.song)["tracks"]["lead"]["engine"]
        self.assertEqual(engine["params"], {"gain_db": -3.0})
        self.assertEqual(engine["param_ids"], {"gain_db": 7})
        self.assertEqual(engine["state"]["sha256"], self.state["sha256"])
        after_params = (self.song / "song.json").read_bytes()
        cli({"type": "vst3", "path": str(self.fake)})
        self.assertEqual((self.song / "song.json").read_bytes(), after_params, "choosing the same plug-in wrote the song")
        cli({"type": "vst3", "path": str(self.fake), "state": self.new_state})
        engine = project.load_song(self.song)["tracks"]["lead"]["engine"]
        self.assertEqual(engine["state"]["sha256"], self.new_state["sha256"])
        self.assertNotEqual(engine["state"]["sha256"], self.state["sha256"])
        self.assertNotIn("params", engine, "a new sound does not inherit old overrides")
        self.assertNotIn("param_ids", engine, "a new sound does not inherit old knob numbers")
        cli({"type": "vst3", "path": str(self.fake), "preset": "Fresh"})
        engine = project.load_song(self.song)["tracks"]["lead"]["engine"]
        self.assertEqual(engine.get("preset"), "Fresh")
        self.assertNotIn("state", engine)

if __name__ == "__main__":
    unittest.main()
