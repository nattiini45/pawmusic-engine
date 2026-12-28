"""Recordings kept once: new audio stays out of Git, is never written over, and every version says which
files it needs. Real song folders, real Git.
"""
import errno
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(os.environ.get("PAWMUSIC_REPO") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(ROOT / "Tools"))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import ingest  # noqa: E402
import project  # noqa: E402
import recordings  # noqa: E402
import versions  # noqa: E402

OLD_GITIGNORE = ".paw_cache/\nrenders/\n.pawmusic/\n*.tmp\n"


def wav(path: Path, value: float, frames: int = 4800) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.full(frames, value, np.float32), 48000, subtype="FLOAT")
    return path


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


class Song(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()
        self.song = self.tmp / "song"
        project.init_song(self.song, name="Test Harbor", bars=1)
        # A song made before this: its .gitignore does not know the folder.
        (self.song / ".gitignore").write_text(OLD_GITIGNORE, encoding="utf-8", newline="\n")

    def take(self, value: float, name: str = "voice") -> str:
        source = wav(self.tmp / "in" / f"{name}-{value}.wav", value)
        return Path(ingest.import_audio(self.song, source, name)["file"]).relative_to(self.song).as_posix()

    def source(self, track: str = "voice") -> str:
        return project.load_song(self.song)["tracks"][track]["source"]

    def notices(self) -> str:
        return " ".join(row["text"] for row in project.song_notices(self.song, project.load_song(self.song)))

    def kept(self) -> dict[str, bytes]:
        return {p.relative_to(self.song).as_posix(): p.read_bytes()
                for p in sorted((self.song / "recordings").glob("*")) if p.is_file()}

    def two_versions(self):
        """An old recording Git holds, then two new takes, each saved as a version."""
        old = wav(self.song / "stems/bed.wav", 0.3)
        project.add_track(self.song, "bed", "stem", "stems/bed.wav")
        first = self.take(0.1)
        project.add_track(self.song, "voice", "stem", first)
        one = project.snapshot(self.song, "one")
        second = self.take(0.2)
        project.update_track(self.song, "voice", source=second)
        two = project.snapshot(self.song, "two")
        return old, first, second, one, two


class KeptOnce(Song):
    def test_a_new_recording_is_named_by_its_content_and_never_written_again(self):
        first = self.take(0.1)
        self.assertRegex(first, r"^recordings/voice-[0-9a-f]{8}\.wav$")
        before = (self.song / first).stat().st_mtime_ns
        self.assertEqual(self.take(0.1), first)
        other = self.take(0.2)
        self.assertNotEqual(other, first)
        self.assertEqual((self.song / first).stat().st_mtime_ns, before)
        self.assertEqual(len(self.kept()), 2)

    def test_each_version_lists_it_and_git_does_not_hold_it(self):
        _old, first, second, one, two = self.two_versions()
        tracked = git(self.song, "ls-files").split()
        self.assertIn("stems/bed.wav", tracked)
        self.assertEqual([name for name in tracked if name.startswith("recordings/")], [])
        for commit, rel in ((one, first), (two, second)):
            listed = json.loads(git(self.song, "show", f"{commit}:recordings.json"))
            self.assertEqual(listed, {rel: {"sha256": project.file_sha256(self.song / rel),
                                            "bytes": (self.song / rel).stat().st_size}})
        self.assertEqual(git(self.song, "status", "--porcelain", "--untracked-files=all", "--", "recordings"), "")

    def test_the_trip_to_an_old_version_and_back_keeps_every_recording(self):
        old, first, second, one, two = self.two_versions()
        files = self.kept()
        for commit, rel in ((one, first), (two, second), (one, first)):
            project.restore_snapshot(self.song, commit)
            self.assertEqual(self.source(), rel)
            self.assertEqual(self.kept(), files)
            self.assertTrue(old.is_file())
        project.undo(self.song)
        self.assertEqual(self.source(), second)

    def test_an_old_version_is_heard_from_links_or_copies(self):
        _old, first, _second, one, _two = self.two_versions()
        files = self.kept()
        heard = versions.prepare(self.song, one)
        self.assertFalse(heard["partial"], heard)
        for cached in (self.song / ".pawmusic/versions").glob("*.json"):
            cached.unlink()
        with patch.object(os, "link", side_effect=OSError(errno.EPERM, "no links here")):
            self.assertEqual(versions.prepare(self.song, one)["audio"], heard["audio"])
        self.assertEqual(self.kept(), files)

    def test_a_track_snapshot_names_it_and_brings_it_back(self):
        first = self.take(0.1)
        project.add_track(self.song, "voice", "stem", first)
        saved = versions.save_tracks(self.song, ["voice"], "Take one")
        self.assertNotIn(first, git(self.song, "ls-tree", "-r", "--name-only", saved["commit"]).split())
        self.assertNotIn("warning", saved)
        project.update_track(self.song, "voice", source=self.take(0.2))
        versions.restore_scope(self.song, saved["ref"], ["voice"])
        self.assertEqual(self.source(), first)

    def test_a_recording_git_already_holds_stays_in_git(self):
        wav(self.song / "recordings/mine.wav", 0.4)
        git(self.song, "init", "-q") if not (self.song / ".git").is_dir() else None
        git(self.song, "add", "-f", "recordings/mine.wav")
        git(self.song, "-c", "user.email=a@example.invalid", "-c", "user.name=a", "commit", "-qm", "by hand")
        project.add_track(self.song, "mine", "stem", "recordings/mine.wav")
        commit = project.snapshot(self.song, "with mine")
        self.assertIn("recordings/mine.wav", git(self.song, "ls-tree", "-r", "--name-only", commit).split())


class Failures(Song):
    def test_a_missing_recording_is_named_and_nothing_else_is_lost(self):
        _old, first, second, one, two = self.two_versions()
        aside = self.tmp / "aside.wav"
        (self.song / second).rename(aside)
        self.assertIn(Path(second).name, self.notices())
        self.assertIn("missing", self.notices())
        project.update_track(self.song, "bed", gain_db=-3)
        three = project.snapshot(self.song, "without the file")
        self.assertIn(second, json.loads(git(self.song, "show", f"{three}:recordings.json")))
        project.restore_snapshot(self.song, one)
        self.assertEqual(self.source(), first)
        with self.assertRaisesRegex(FileNotFoundError, Path(second).name):
            versions.prepare(self.song, two)
        before = (self.song / "song.json").read_bytes()
        with self.assertRaisesRegex(FileNotFoundError, Path(second).name):
            versions.restore_scope(self.song, two, ["voice"])
        self.assertEqual((self.song / "song.json").read_bytes(), before)
        aside.rename(self.song / second)
        versions.restore_scope(self.song, two, ["voice"])
        self.assertEqual(self.source(), second)

    def test_a_missing_recording_only_blocks_previews_that_would_play_it(self):
        _old, first, _second, one, _two = self.two_versions()
        project.restore_snapshot(self.song, one)
        part = versions.save_tracks(self.song, ["bed", "voice"], "Both")
        project.update_track(self.song, "voice", source=self.take(0.2))
        (self.song / first).unlink()
        for ref in (one, part["ref"]):
            heard = versions.prepare_pane(self.song, ref, ["bed"], "solo")
            self.assertEqual([lane["id"] for lane in heard["lanes"]], ["bed"])
            self.assertFalse(heard["partial"], heard)
            with self.assertRaisesRegex(FileNotFoundError, Path(first).name):
                versions.prepare_pane(self.song, ref, ["voice"], "solo")
        self.assertFalse(versions.prepare_pane(self.song, one, ["bed"], "mix")["partial"])

    def test_a_git_clone_says_which_recordings_it_lacks(self):
        _old, _first, second, _one, _two = self.two_versions()
        clone = self.tmp / "clone"
        subprocess.run(["git", "clone", "-q", str(self.song), str(clone)], check=True, capture_output=True)
        rows = project.song_notices(clone, project.load_song(clone))
        self.assertTrue(any(Path(second).name in row["text"] for row in rows), rows)

    def test_a_recording_another_program_changed_is_named_and_kept(self):
        _old, first, _second, one, _two = self.two_versions()
        wav(self.song / first, 0.9)
        project.restore_snapshot(self.song, one)
        self.assertIn("changed by another program", self.notices())
        self.assertEqual(sf.read(self.song / first)[0][0], np.float32(0.9))
        with self.assertRaisesRegex(ValueError, "changed by another program"):
            versions.prepare(self.song, one)

    def test_a_full_drive_leaves_nothing_behind(self):
        project.add_track(self.song, "voice", "stem", self.take(0.1))
        files, song = self.kept(), (self.song / "song.json").read_bytes()

        def full(source, target, *a, **k):
            Path(target).write_bytes(Path(source).read_bytes()[:100])
            raise OSError(errno.ENOSPC, "No space left on device")

        with patch.object(shutil, "copyfile", full), self.assertRaises(OSError):
            recordings.keep(self.song, wav(self.tmp / "in/new.wav", 0.5), "voice")
        self.assertEqual((self.kept(), (self.song / "song.json").read_bytes()), (files, song))

    def test_a_drive_that_cannot_link_is_checked_for_room_before_copying(self):
        _old, _first, _second, one, _two = self.two_versions()
        low = shutil._ntuple_diskusage(10, 10, 0)
        with patch.object(os, "link", side_effect=OSError(errno.EPERM, "no")), patch.object(shutil, "disk_usage", return_value=low):
            with self.assertRaisesRegex(OSError, "not enough free space"):
                versions.prepare(self.song, one)

    def test_a_kill_while_a_recording_is_written_leaves_the_song_as_it_was(self):
        project.add_track(self.song, "voice", "stem", self.take(0.1))
        files, song = self.kept(), (self.song / "song.json").read_bytes()
        script = (
            "import sys, time; sys.path.insert(0, sys.argv[1]); import recordings\n"
            "with recordings.new(sys.argv[2], 'voice') as made:\n"
            "    made.path.write_bytes(b'half a file'); print('written', flush=True); time.sleep(60)\n")
        child = subprocess.Popen([sys.executable, "-B", "-c", script, str(ROOT / "Tools"), str(self.song)],
                                 stdout=subprocess.PIPE, text=True)
        self.assertEqual(child.stdout.readline().strip(), "written")
        child.kill()
        child.wait()
        child.stdout.close()
        visible = {name: data for name, data in self.kept().items() if not Path(name).name.startswith(".")}
        self.assertEqual((visible, (self.song / "song.json").read_bytes()), (files, song))
        commit = project.snapshot(self.song, "after")
        self.assertEqual(list(json.loads(git(self.song, "show", f"{commit}:recordings.json"))), list(files))
        self.assertNotIn(".new-", git(self.song, "status", "--porcelain", "--untracked-files=all"))


if __name__ == "__main__":
    unittest.main()
