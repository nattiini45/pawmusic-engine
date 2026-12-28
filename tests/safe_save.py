#!/usr/bin/env python3
"""A MIDI or JSON save that stops part way leaves the complete old file or the complete new one."""

from __future__ import annotations

import errno
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
import midi_ops as midi  # noqa: E402
import project  # noqa: E402

# One save in a process of its own, stopped where the test says, as a crash, a power cut or a full drive would.
CHILD = r"""
import os, signal, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import midi_ops as midi
source, target, fault, point = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5])
doc = midi.read_midi(source)
if fault in ("killed", "refused"):
    import resource
    signal.signal(signal.SIGXFSZ, signal.SIG_DFL if fault == "killed" else signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (point, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
else:
    calls = [0]
    def stops(name):
        real = getattr(os, name)
        def step(*args, **kwargs):
            calls[0] += 1
            if calls[0] == point:
                if name == "write":  # half of it reaches the drive
                    real(args[0], bytes(args[1][:len(args[1]) // 2]))
                if fault == "hold":
                    Path(str(source) + ".held").write_text("")
                    time.sleep(60)
                os._exit(9)
            return real(*args, **kwargs)
        setattr(os, name, step)
    for name in ("write", "ftruncate", "fsync", "link", "unlink"):
        stops(name)
midi.write_midi(doc, target)
"""


def song_of(count: int, pitch: int):
    notes = [midi.Note(i * 0.5, 0.25, pitch + i % 7, 60 + i % 40, 0, 0) for i in range(count)]
    return midi.MidiDocument(960, 120.0, (4, 4), notes, [])


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.scratch = Path(tmp.name)
        self.root = self.scratch / "song"
        self.root.mkdir()
        elsewhere = patch.dict(os.environ, {"PAWMUSIC_RESTORE_DIR": str(self.scratch / "restore")})
        elsewhere.start()
        self.addCleanup(elsewhere.stop)

    def contents(self, count, pitch):
        path = self.scratch / f"{count}-{pitch}.mid"
        midi.write_midi(song_of(count, pitch), path)
        return path, path.read_bytes()

    def child(self, source, target, fault, point, **kwargs):
        return subprocess.Popen([sys.executable, "-B", "-c", CHILD, str(ROOT / "Tools"), str(source), str(target),
                                 fault, str(point)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs)

    def save_stopping(self, source, target, fault, point):
        child = self.child(source, target, fault, point)
        _, error = child.communicate(timeout=60)
        return child.returncode, error.decode("utf-8", "replace")

    def torn(self, target, sizes=(300, 3)):
        """Leave target cut short by a save that died, and return the old and new contents."""
        _, old = self.contents(sizes[0], 40)
        source, new = self.contents(sizes[1], 72)
        for point in range(1, 40):
            target.write_bytes(old)
            code, error = self.save_stopping(source, target, "step", point)
            self.assertIn(code, (0, 9), error)
            if target.read_bytes() not in (old, new):
                return old, new
            midi.safe_save.restore(target)
        self.fail("no step left the file part way")

    def leftovers(self):
        return sorted(p.name for p in self.root.iterdir())


class Interrupted(Case):
    @unittest.skipIf(os.name == "nt", "needs a POSIX file size limit")
    def test_a_save_the_system_stops_part_way_leaves_a_whole_file(self):
        for sizes in ((3, 300), (300, 3), (300, 320)):
            _, old = self.contents(sizes[0], 40)
            source, new = self.contents(sizes[1], 72)
            for point in sorted({0, 1, 20, len(old) // 2, len(new) // 2, len(new) - 1, len(old) + len(new)}):
                for fault in ("killed", "refused"):
                    with self.subTest(sizes=sizes, bytes=point, fault=fault):
                        target = self.root / "bass.mid"
                        target.write_bytes(old)
                        self.save_stopping(source, target, fault, point)
                        midi.read_midi(target)
                        self.assertIn(target.read_bytes(), (old, new))

    def test_a_save_that_dies_at_any_step_is_whole_after_the_next_read(self):
        for sizes in ((3, 300), (300, 3), (300, 320)):
            _, old = self.contents(sizes[0], 40)
            source, new = self.contents(sizes[1], 72)
            died, cut = 0, 0
            for point in range(1, 60):
                with self.subTest(sizes=sizes, step=point):
                    target = self.root / "bass.mid"
                    target.write_bytes(old)
                    code, error = self.save_stopping(source, target, "step", point)
                    self.assertIn(code, (0, 9), error)
                    cut += target.read_bytes() not in (old, new)
                    midi.read_midi(target)
                    self.assertIn(target.read_bytes(), (old, new))
                    self.assertEqual([n for n in self.leftovers() if not n.endswith(".tmp")], ["bass.mid"])
                if code == 0:
                    break
                died += 1
            self.assertEqual(code, 0)
            self.assertGreaterEqual(died, 6)
            self.assertGreaterEqual(cut, 1)

    def test_a_new_file_that_dies_at_any_step_is_absent_or_whole(self):
        source, new = self.contents(300, 72)
        died = 0
        for point in range(1, 20):
            target = self.root / f"take-{point}.mid"
            code, error = self.save_stopping(source, target, "step", point)
            self.assertIn(code, (0, 9), error)
            if target.exists():
                self.assertEqual(target.read_bytes(), new, f"step {point}")
            if code == 0:
                break
            died += 1
        self.assertEqual(code, 0)
        self.assertGreaterEqual(died, 3)

    def test_a_full_drive_at_any_write_leaves_the_old_file_at_once(self):
        _, old = self.contents(3, 40)
        _, new = self.contents(300, 72)
        real = os.write
        failed = 0
        for point in range(1, 12):
            target = self.root / "bass.mid"
            target.write_bytes(old)
            calls = []

            def full(fd, data):
                calls.append(fd)
                if len(calls) == point:
                    real(fd, bytes(data[:len(data) // 2]))
                    raise OSError(errno.ENOSPC, "No space left on device")
                return real(fd, data)

            with patch("os.write", full):
                try:
                    midi.write_midi(song_of(300, 72), target)
                except OSError as exc:
                    failed += 1
                    self.assertEqual(exc.errno, errno.ENOSPC)
                    self.assertIn("left untouched", str(exc))
                    self.assertEqual(target.read_bytes(), old)
                    self.assertEqual(self.leftovers(), ["bass.mid"])
                    continue
            self.assertEqual(target.read_bytes(), new)
            break
        self.assertGreaterEqual(failed, 3)

    def test_a_drive_that_stays_full_keeps_the_record_until_it_can_restore(self):
        target = self.root / "bass.mid"
        _, old = self.contents(300, 40)
        target.write_bytes(old)
        real = os.write
        calls = []

        def stays_full(fd, data):
            calls.append(fd)
            if len(calls) >= 2:  # the record goes through, half of the file, then nothing
                if len(calls) == 2:
                    real(fd, bytes(data[:len(data) // 2]))
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(fd, data)

        with patch("os.write", stays_full):
            with self.assertRaises(OSError):
                midi.write_midi(song_of(300, 72), target)
            self.assertNotEqual(target.read_bytes(), old)
            with self.assertRaisesRegex(OSError, "could not be restored"):
                midi.read_midi(target)
        self.assertEqual(len(midi.read_midi(target).notes), 300)
        self.assertEqual(target.read_bytes(), old)
        self.assertEqual(self.leftovers(), ["bass.mid"])

    def test_saving_again_first_puts_the_old_contents_back(self):
        target = self.root / "bass.mid"
        old, _ = self.torn(target)
        real = os.ftruncate
        seen = []

        def look(fd, size):
            seen.append(target.read_bytes())
            return real(fd, size)

        with patch("os.ftruncate", look):
            midi.write_midi(song_of(5, 50), target)
        self.assertEqual(seen[0], old)
        self.assertEqual(len(midi.read_midi(target).notes), 5)
        self.assertEqual(self.leftovers(), ["bass.mid"])

    def test_opening_the_song_restores_a_file_nobody_read_yet(self):
        project.init_song(self.root, bars=4)
        target = self.root / "midi/bass.mid"
        midi.write_midi(song_of(3, 40), target)
        project.add_track(self.root, "bass", "midi", "midi/bass.mid")
        old, _ = self.torn(target)
        project.load_song(self.root)
        self.assertEqual(target.read_bytes(), old)
        self.assertEqual(os.listdir(target.parent), ["bass.mid"])

    def test_a_song_folder_moved_after_the_crash_still_restores(self):
        target = self.root / "bass.mid"
        old, _ = self.torn(target)
        moved = self.scratch / "moved"
        self.root.rename(moved)
        midi.safe_save.restore(moved / "bass.mid")
        self.assertEqual((moved / "bass.mid").read_bytes(), old)

    def test_another_file_put_there_after_the_crash_is_left_and_the_old_one_is_set_aside(self):
        target = self.root / "bass.mid"
        old, _ = self.torn(target)
        _, theirs = self.contents(20, 55)
        target.write_bytes(theirs)
        midi.read_midi(target)
        self.assertEqual(target.read_bytes(), theirs)
        kept = [p for p in self.root.iterdir() if p.name.startswith(".paw-kept-")]
        self.assertEqual(len(kept), 1)
        self.assertIn(old, kept[0].read_bytes())
        midi.write_midi(song_of(4, 50), target)
        self.assertEqual(len(midi.read_midi(target).notes), 4)

    def replaced_during_restore(self, name, when):
        """Another program renames its own file over the torn one just as the restore reaches one step."""
        target = self.root / "bass.mid"
        old, _ = self.torn(target)
        other, theirs = self.contents(20, 55)
        real = getattr(midi.safe_save.os, name) if name == "open" else midi.safe_save._overwrite

        def meanwhile(*args, **kwargs):
            if when(target, *args) and other.exists():
                os.replace(other, target)
            return real(*args, **kwargs)

        with patch.object(midi.safe_save.os if name == "open" else midi.safe_save, name, meanwhile):
            midi.safe_save.restore(target)
        self.assertEqual(target.read_bytes(), theirs)
        kept = [p for p in self.root.iterdir() if p.name.startswith(".paw-kept-")]
        self.assertEqual(len(kept), 1)
        self.assertIn(old, kept[0].read_bytes())

    def test_a_file_put_there_before_the_restore_opens_it_is_not_overwritten(self):
        self.replaced_during_restore("open", lambda target, path, flags, *_: Path(path) == target and flags & os.O_RDWR)

    @unittest.skipIf(os.name == "nt", "Windows refuses to rename over an open file")
    def test_a_file_put_there_while_the_old_contents_go_back_keeps_them_aside(self):
        self.replaced_during_restore("_overwrite", lambda target, *_: True)

    def test_a_save_is_refused_while_the_old_contents_cannot_be_set_aside(self):
        target = self.root / "bass.mid"
        old, _ = self.torn(target)
        _, theirs = self.contents(20, 55)
        target.write_bytes(theirs)
        with patch.object(midi.safe_save.os, "replace", side_effect=PermissionError(errno.EACCES, "held open")):
            with self.assertRaises(PermissionError):
                midi.write_midi(song_of(4, 50), target)
        self.assertEqual(target.read_bytes(), theirs)
        self.assertTrue(any(old in p.read_bytes() for p in self.root.iterdir() if p.name.startswith(".paw-")))

    def test_a_file_removed_after_the_crash_stays_removed(self):
        target = self.root / "bass.mid"
        self.torn(target)
        target.unlink()
        midi.safe_save.restore(target)
        self.assertFalse(target.exists())

    def test_a_save_still_running_is_waited_for_and_never_undone(self):
        target = self.root / "bass.mid"
        _, old = self.contents(300, 40)
        source, _ = self.contents(3, 72)
        target.write_bytes(old)
        held = Path(str(source) + ".held")
        # Step 5 is the first write to the target; four steps go into the record before it.
        child = self.child(source, target, "hold", 5)
        try:
            for _ in range(600):
                if held.exists():
                    break
                time.sleep(0.05)
            self.assertTrue(held.exists())
            now = target.read_bytes()
            self.assertNotEqual(now, old)
            with patch.object(midi.safe_save, "_WAIT_S", 0.2):
                midi.safe_save.restore(target)
                self.assertEqual(target.read_bytes(), now)
                with self.assertRaisesRegex(TimeoutError, "still saving"):
                    midi.write_midi(song_of(4, 50), target)
        finally:
            child.kill()
            child.communicate()
        midi.safe_save.restore(target)
        self.assertEqual(target.read_bytes(), old)

    @unittest.skipIf(os.name == "nt" or os.geteuid() == 0, "needs POSIX permissions that apply to the caller")
    def test_a_folder_that_takes_no_new_files_is_restored_from_the_record_kept_elsewhere(self):
        target = self.root / "bass.mid"
        _, old = self.contents(300, 40)
        source, new = self.contents(3, 72)
        target.write_bytes(old)
        self.root.chmod(0o500)
        self.addCleanup(self.root.chmod, 0o700)
        code, error = self.save_stopping(source, target, "step", 5)
        self.assertEqual(code, 9, error)
        self.assertNotIn(target.read_bytes(), (old, new))
        midi.read_midi(target)
        self.assertEqual(target.read_bytes(), old)
        self.assertEqual(os.listdir(self.scratch / "restore"), [])

    @unittest.skipIf(os.name == "nt", "making a link needs extra rights on Windows")
    def test_a_save_through_a_link_is_restored_through_either_name_and_stays_linked(self):
        real, link = self.scratch / "real.mid", self.root / "bass.mid"
        real.write_bytes(self.contents(1, 40)[1])
        link.symlink_to(real)
        inode = real.stat().st_ino
        old, _ = self.torn(link)
        midi.safe_save.restore(real)
        self.assertEqual(real.read_bytes(), old)
        self.assertTrue(link.is_symlink())
        self.assertEqual(real.stat().st_ino, inode)


class Judged(unittest.TestCase):
    def test_only_a_part_written_save_counts_as_cut_short(self):
        cut = midi.safe_save._cut_short
        old, new = b"aaaaaa", b"bbbbbbbbbb"
        for now in (b"aaaaaabb", b"bbbaaa", b"bbbbbbbbb\0", b"aaaaaa\0\0\0\0"):
            self.assertTrue(cut(now, old, new), now)
        for now in (b"", b"aaaa", b"cccccc", b"aaaaaaaaaa", b"bbbbbbbbbbb"):
            self.assertFalse(cut(now, old, new), now)


if __name__ == "__main__":
    unittest.main()
