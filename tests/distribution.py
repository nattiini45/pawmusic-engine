"""Offline safety checks. No runner, network, DAW or installed libraries required."""

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
import layout  # ty: ignore[unresolved-import]  # Tools on sys.path
import studio_dist as dist  # ty: ignore[unresolved-import]


class Distribution(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.member = "Piano/sample.wav"
        self.expected = {self.member: hashlib.sha256(b"input").hexdigest()}

    def test_bad_cache_no_fallback(self):
        file = self.base / "test.zip"
        spec = dict(bytes=5, sha256=self.expected[self.member], url="https://example.invalid/test.zip")
        with self.assertRaises(FileNotFoundError):
            dist.obtain(file, spec, offline=True)
        file.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            dist.obtain(file, spec, offline=False)
        self.assertEqual(file.read_bytes(), b"wrong")
        file.write_bytes(b"input")
        dist.obtain(file, spec, offline=True)

    def test_member_checks(self):
        for i, extra in enumerate(["../escape", "Piano/SAMPLE.wav", "inject.dll", "C:/outside"]):
            path = self.base / f"{i}.zip"
            with zipfile.ZipFile(path, "x") as z:
                z.writestr(self.member, b"input")
                z.writestr(extra, b"other")
            with self.assertRaises(ValueError):
                dist.unpack(path, self.base, self.expected)
            self.assertFalse((self.base / self.member).exists())
        path = self.base / "complete.zip"
        with zipfile.ZipFile(path, "x") as z:
            z.writestr(self.member, b"input")
        dist.unpack(path, self.base, self.expected)
        dist.verify_files(self.base, self.expected)
        (self.base / self.member).write_bytes(b"tamper")
        with self.assertRaises(ValueError):
            dist.verify_files(self.base, self.expected)
        with self.assertRaises(FileExistsError):
            dist.unpack(path, self.base, self.expected)

    def test_pack_boundary(self):
        sets = dist.selections()
        self.assertTrue(all(sets.values()))
        for group, files in sets.items():
            for k in files:
                self.assertNotIn(".git", Path(k).parts)
                self.assertNotIn("Flint", Path(k).parts)
                self.assertNotIn("Uninstall.exe", k)
                if group in dist.PACKS:
                    self.assertNotIn(Path(k).suffix.lower(), {".dll", ".exe", ".mid", ".mmp", ".py"})
        self.assertIn("Willow/Source/Recorder/provenance.json", sets["acoustic"])
        self.assertIn("Sources/Ixox/LICENSE", sets["sources"])

    def test_instrument_sources_match_the_pinned_builds(self):
        # A change to an instrument reaches no one until it is rebuilt and pinned.
        built_from = dist.load(dist.MANIFEST).get("built_from", {})
        for name in dist.VOICES:
            with self.subTest(name):
                self.assertEqual(built_from.get(name), dist.source_fingerprint(name),
                                 f"plugins/{name} or plugins/common changed after the pinned {name} was built. Run "
                                 f"instruments.py build {name}, then package_studio.py with --sound (STUDIO.md).")

    def test_packing_refuses_a_build_of_other_sources(self):
        import package_studio

        (self.base / "Cedar.latest").write_text(json.dumps(dict(folder="Cedar", sources="before")), encoding="utf-8")
        built = self.base / "Cedar/Cedar.vst3/Contents/x86_64-win/Cedar.vst3"
        built.parent.mkdir(parents=True)
        built.write_bytes(b"MZ built before an edit")
        (self.base / "out").mkdir()
        with self.assertRaisesRegex(ValueError, "Cedar's sources changed since its last build"):
            package_studio.rebuilt(self.base / "out", self.base, self.base / "tmp", 3, "tag", ["Cedar"])

    def test_instrument_sources_include_the_shared_files(self):
        files = {path.relative_to(ROOT).as_posix() for path in layout.source_files("Axle")}
        self.assertLessEqual({"plugins/Axle/Axle.cpp", "plugins/Axle/samples.json", "plugins/common/pickup.hpp",
                              "plugins/common/paw.hpp", "plugins/common/pickup_bank.py",
                              "plugins/common/bankkit.py"}, files)

    def test_existing_rack(self):
        rack = self.base / ".runtime"
        rack.mkdir()
        with self.assertRaises(FileExistsError):
            dist.ensure_fresh(self.base)
        self.assertTrue(rack.is_dir())


class Cut(BaseException):
    """The process stops here: nothing after it runs, as with a closed window or lost power."""


class Update(unittest.TestCase):
    """A rack of a few small files, installed and updated by the real installer code."""

    OLD = {"banks": {"Piano/sample.wav": b"tone"}, "instruments": {"Cedar/Cedar.vst3": b"old reader"}}
    NEW = {"banks": {"Piano/sample.wav": b"tone"},
           "instruments": {"Cedar/Cedar.vst3": b"new reader", "Cedar/sound-2/Cedar.vst3": b"rebuilt"}}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.rack = self.base / ".runtime"
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("PAWMUSIC_HOME", None)
        self.patch(ROOT=self.base, D=self.rack, LOCKS={}, seven_zip=lambda: "7z")
        self.publish(self.OLD)
        dist.install(self.base / "cache-1", True)
        (self.rack / "pawhost").mkdir()
        (self.rack / "pawhost/host").write_bytes(b"built here")
        self.publish(self.NEW)

    def patch(self, **values):
        for name, value in values.items():
            patcher = mock.patch.object(dist, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def publish(self, release):
        """Pin a release and put its archives in that release's cache folder."""
        number = 1 if release is self.OLD else 2
        cache = self.base / f"cache-{number}"
        cache.mkdir(exist_ok=True)
        archives, groups = {}, {}
        for group, files in release.items():
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as z:
                for name, data in files.items():
                    z.writestr(name, data)
            data = buffer.getvalue()
            archives[group] = dict(file=group + ".zip", bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            groups[group] = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
            # Only an archive the update needs is there to be fetched.
            if release is self.OLD or group == "instruments":
                (cache / (group + ".zip")).write_bytes(data)
        self.patch(plan=lambda: (archives, groups), PACKS=tuple(release))

    def holds(self, folder, release):
        return all((folder / name).is_file() and (folder / name).read_bytes() == data
                   for files in release.values() for name, data in files.items())

    def update(self):
        dist.install(self.base / "cache-2", True)

    def assert_updated(self):
        self.assertTrue(self.holds(self.rack, self.NEW))
        self.assertTrue(self.holds(self.base / ".runtime.previous", self.OLD))
        self.assertFalse((self.base / ".runtime.previous/Cedar/sound-2").exists())
        self.assertEqual((self.rack / "pawhost/host").read_bytes(), b"built here")
        for left in (".runtime.next", ".runtime.outgoing"):
            self.assertFalse((self.base / left).exists(), left)

    def test_update_keeps_the_old_set_and_goes_back(self):
        self.update()  # the banks archive is absent from this cache: nothing in it changed
        self.assert_updated()
        dist.back()
        self.assertTrue(self.holds(self.rack, self.OLD))
        self.assertTrue(self.holds(self.base / ".runtime.previous", self.NEW))

    def test_cut_off_anywhere_leaves_one_complete_set(self):
        rename, remove, unpack, verify = Path.rename, shutil.rmtree, dist.unpack, dist.verify_files

        def renames(limit):
            done = []

            def step(path, target):
                if len(done) == limit:
                    raise Cut()
                done.append(path)
                return rename(path, target)

            return mock.patch.object(Path, "rename", step)

        def half_written(*args, **kwargs):
            unpack(*args, **kwargs)
            raise Cut()

        def unchecked(*args):
            raise Cut()

        points = {
            "while copying": mock.patch.object(dist, "keep", side_effect=Cut()),
            "while unpacking": mock.patch.object(dist, "unpack", half_written),
            "while checking": mock.patch.object(dist, "verify_files", unchecked),
            "before the first rename": renames(0),
            "between the renames": renames(1),
            "after the second rename": renames(2),
        }
        for point, cut in points.items():
            with self.subTest(point):
                with cut, self.assertRaises(Cut):
                    self.update()
                self.assertIs(dist.verify_files, verify)
                complete = [folder.name for folder in self.base.glob(".runtime*")
                            if self.holds(folder, self.OLD) or self.holds(folder, self.NEW)]
                self.assertTrue(complete, point)
                self.update()
                self.assertTrue(self.holds(self.rack, self.NEW))
                for left in (".runtime.next", ".runtime.outgoing"):
                    self.assertFalse((self.base / left).exists(), left)
                remove(self.rack)
                (self.base / ".runtime.previous").rename(self.rack)

    def test_a_rack_in_use_is_left_as_it_is(self):
        rename = Path.rename

        def refused(path, target):
            if path == self.rack:
                raise PermissionError("in use")
            return rename(path, target)

        with mock.patch.object(Path, "rename", refused), self.assertRaisesRegex(PermissionError, "Close PawMusic"):
            self.update()
        self.assertTrue(self.holds(self.rack, self.OLD))
        self.update()
        self.assert_updated()

    def test_going_back_cut_off_or_refused_keeps_both_racks(self):
        self.update()
        rename = Path.rename

        def fails(at, error):
            done = []

            def step(path, target):
                done.append(path)
                if len(done) == at:
                    raise error
                return rename(path, target)

            return mock.patch.object(Path, "rename", step)

        for error in (Cut(), PermissionError("in use"), OSError("refused")):
            for at in (1, 2, 3):
                with self.subTest(error=type(error).__name__, at=at):
                    with fails(at, error), contextlib.suppress(Cut, OSError):
                        dist.back()
                    dist.recover(self.base)
                    # Whichever rack is current, the other one is still kept.
                    current, kept = ((self.NEW, self.OLD) if (self.rack / "Cedar/sound-2").exists()
                                     else (self.OLD, self.NEW))
                    self.assertTrue(self.holds(self.rack, current))
                    self.assertTrue(self.holds(self.base / ".runtime.previous", kept))
                    if current is self.OLD:
                        dist.back()

    def test_a_download_that_does_not_match_changes_nothing(self):
        (self.base / "cache-2/instruments.zip").write_bytes(b"truncated")
        with self.assertRaises(ValueError):
            self.update()
        self.assertTrue(self.holds(self.rack, self.OLD))


def files_under(*folders):
    """Every file under the folders, with its bytes and the moment it was last written."""
    return {path: (path.read_bytes(), path.stat().st_mtime_ns)
            for folder in folders for path in folder.rglob("*") if path.is_file()}


class HandMadeRack(unittest.TestCase):
    """A rack somebody put together by hand: no mark, one instrument of another build, others only in build/."""

    ADDED = ("Cedar", "Copper")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.rack = self.base / ".runtime"
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("PAWMUSIC_HOME", None)

        import perform

        self.perform = perform
        self.released = {layout.rebuilt_path(name, 3): (name + " rebuilt").encode() for name in self.ADDED}
        lock = self.base / "studio.lock.json"
        lock.write_text(json.dumps({"rebuilt": {"3": dict.fromkeys(self.ADDED, "")}}), encoding="utf-8")
        for module, values in (
            (dist, dict(ROOT=self.base, D=self.rack)),
            (layout, dict(D=self.rack, LOCK=lock)),
            (perform, dict(ROOT=self.base, D=self.rack, source_fingerprint=lambda name: "now")),
        ):
            for name, value in values.items():
                patcher = mock.patch.object(module, name, value, create=True)
                patcher.start()
                self.addCleanup(patcher.stop)

        self.put(".runtime/Copper/" + self.plugin("Copper"), b"Copper of another build")
        self.put(".runtime/Walnut/" + self.plugin("Walnut"), b"Walnut")
        self.put(".runtime/sfizz/sfizz.dll", b"sampler")
        self.build("Cedar", sources="before")
        self.publish()

    def plugin(self, name):
        return f"{name}.vst3/Contents/x86_64-win/{name}.vst3"

    def put(self, member, data):
        path = self.base / member
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def build(self, name, **mark):
        """What `instruments.py build` leaves behind."""
        self.put(f"build/{name}.latest", json.dumps(dict(folder=name, **mark)).encode())
        return self.put(f"build/{name}/{self.plugin(name)}", (name + " from build/").encode())

    def publish(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            for name, data in self.released.items():
                z.writestr(name, data)
        data = buffer.getvalue()
        archives = {"sound-3": dict(file="sound-3.zip", bytes=len(data), sha256=hashlib.sha256(data).hexdigest())}
        groups = {"sound-3": {name: hashlib.sha256(raw).hexdigest() for name, raw in self.released.items()}}
        self.put("cache/sound-3.zip", data)
        patcher = mock.patch.object(dist, "plan", lambda: (archives, groups))
        patcher.start()
        self.addCleanup(patcher.stop)

    def setup_cmd(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            portable = dist.install(self.base / "cache", True)
        self.assertFalse(portable)
        return out.getvalue()

    def assert_untouched(self, before):
        self.assertEqual({path: state for path, state in files_under(self.rack, self.base / "build").items()
                          if path in before}, before)

    def test_only_the_rebuilt_instruments_are_added(self):
        before = files_under(self.rack, self.base / "build")
        said = self.setup_cmd()
        self.assert_untouched(before)
        new = set(files_under(self.rack, self.base / "build")) - set(before)
        self.assertEqual(new, {self.rack / name for name in self.released})
        for name, data in self.released.items():
            self.assertEqual((self.rack / name).read_bytes(), data)
        for left in (".runtime/.studio-distribution", ".runtime/.studio-adding", ".runtime.next",
                     ".runtime.previous", ".runtime.outgoing"):
            self.assertFalse((self.base / left).exists(), left)
        self.assertIn("put together by hand", said)
        self.assertIn("Added Cedar/sound-3", said)
        self.assertIn("The rest of this rack is your own", said)
        # A second run needs no download and writes nothing.
        (self.base / "cache/sound-3.zip").unlink()
        after = files_under(self.rack)
        self.assertIn("Already there: Cedar/sound-3, Copper/sound-3", self.setup_cmd())
        self.assertEqual(files_under(self.rack), after)

    def test_older_songs_play_what_they_did_and_newer_ones_the_rebuild(self):
        where = self.perform.where
        older = {name: where(name, 1) for name in ("Cedar", "Copper", "Walnut")}
        self.assertEqual(older["Cedar"], self.base / "build/Cedar" / self.plugin("Cedar"))
        self.assertEqual(older["Copper"], self.rack / "Copper" / self.plugin("Copper"))
        self.setup_cmd()
        self.assertEqual({name: where(name, 1) for name in older}, older)
        for name in self.ADDED:
            self.assertEqual(where(name, 3), self.rack / name / "sound-3" / self.plugin(name))
            self.assertEqual(where(name), where(name, 3))

    def test_a_newer_sound_without_its_instrument_is_never_replaced_silently(self):
        for name in ("Copper", "Cedar"):  # installed by hand, and only in build/ from other sources
            with self.subTest(name), self.assertRaisesRegex(FileNotFoundError, "Run setup.cmd"):
                self.perform.where(name, 3)

    def test_a_build_of_the_current_sources_stands_in_and_is_named(self):
        import vst_host

        built = self.build("Cedar", sources="now")
        with contextlib.redirect_stderr(io.StringIO()), vst_host.collect_notes() as notes:
            self.assertEqual(self.perform.where("Cedar", 3), built)
        self.assertIn("plays your own build in Cedar of build/", " ".join(notes))
        self.setup_cmd()
        self.assertEqual(self.perform.where("Cedar", 3), self.rack / "Cedar/sound-3" / self.plugin("Cedar"))

    def test_another_file_in_the_way_is_left_as_it_is(self):
        mine = self.put(".runtime/Copper/sound-3/notes.txt", b"mine")
        before = files_under(self.rack)
        said = self.setup_cmd()
        self.assert_untouched(before)
        self.assertEqual(list(mine.parent.iterdir()), [mine])
        self.assertIn("Left as it is: Copper/sound-3", said)
        self.assertEqual((self.rack / "Cedar/sound-3" / self.plugin("Cedar")).read_bytes(), b"Cedar rebuilt")

    def test_stopped_anywhere_and_run_again(self):
        rename, unpack, verify = Path.rename, dist.unpack, dist.verify_files
        wanted = {self.rack / name: data for name, data in self.released.items()}

        def renames(limit):
            done = []

            def step(path, target):
                if len(done) == limit:
                    raise Cut()
                done.append(path)
                return rename(path, target)

            return mock.patch.object(Path, "rename", step)

        def half_written(*args, **kwargs):
            unpack(*args, **kwargs)
            raise Cut()

        def unchecked(*args):
            raise Cut()

        points = {
            "while unpacking": mock.patch.object(dist, "unpack", half_written),
            "while checking": mock.patch.object(dist, "verify_files", unchecked),
            "before the first folder": renames(0),
            "between the folders": renames(1),
        }
        before = files_under(self.rack, self.base / "build")
        for point, cut in points.items():
            with self.subTest(point):
                with cut, self.assertRaises(Cut):
                    self.setup_cmd()
                self.assertIs(dist.verify_files, verify)
                self.assert_untouched(before)
                for path, data in wanted.items():
                    self.assertTrue(not path.parents[3].exists() or path.read_bytes() == data, path)
                self.setup_cmd()
                self.assert_untouched(before)
                for path, data in wanted.items():
                    self.assertEqual(path.read_bytes(), data)
                    shutil.rmtree(path.parents[3])

    def test_a_rebuild_not_yet_added_is_not_offered_for_replacement(self):
        import versions

        song = {"sound": 3, "tracks": {"a": {"kind": "midi", "engine": {"type": "paw", "name": "Cedar"}}}}
        with mock.patch.object(self.perform, "names", lambda: ["Cedar"]):
            self.assertEqual(versions.missing_instruments(song), [])

    def test_there_is_no_earlier_rack_to_go_back_to(self):
        self.setup_cmd()
        before = files_under(self.rack)
        with self.assertRaisesRegex(FileNotFoundError, "put together by hand.*no earlier rack"):
            dist.back()
        self.assertEqual(files_under(self.rack), before)


if __name__ == "__main__":
    unittest.main()
