"""Portable crash recovery with an actual abruptly terminated publisher."""
import contextlib
import errno
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "Tools"
sys.path.insert(0, str(TOOLS))
import daw
import project
from publication import PublishBusy, publish


class Publication(unittest.TestCase):
    def test_interruption_and_repair(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            marker = folder / ".publishing"
            other = folder / "keep.txt"
            other.write_bytes(b"untouched")
            script = """import os, sys
from pathlib import Path
from publication import publish
with publish(Path(sys.argv[1])):
    os._exit(17)
"""
            result = subprocess.run([sys.executable, "-B", "-c", script, temp], cwd=TOOLS)
            self.assertEqual(result.returncode, 17)
            self.assertTrue(marker.exists())
            with self.assertRaises(PublishBusy), publish(folder):
                self.fail("Incomplete render was considered safe for mastering")
            with publish(folder, recover=True) as transaction:
                with self.assertRaises(PublishBusy), publish(folder, recover=True):
                    self.fail("Concurrent writer entered")
                self.assertTrue(marker.exists())
            with self.assertRaises(RuntimeError), publish(folder):
                raise RuntimeError("interrupted")
            with self.assertRaises(OSError), publish(folder, recover=True) as retry:
                retry.rolled_back = True
                raise OSError("failed retry")
            self.assertTrue(marker.exists())
            daw._publish_render(folder, {}, {}, np.zeros((500, 2), dtype="f"), {"master_flac": None})
            self.assertFalse(marker.exists())
            self.assertTrue((folder / "render_receipt.json").is_file())
            self.assertEqual(other.read_bytes(), b"untouched")
            marker.mkdir()
            with self.assertRaises(PublishBusy), publish(folder, recover=True):
                self.fail("Legacy marker has unknown ownership")
            self.assertTrue(marker.is_dir())

    @unittest.skipIf(os.name == "nt", "flock is POSIX")
    def test_a_marker_written_without_the_lock_is_not_taken_over_once_locking_works(self):
        import fcntl

        real, failures = fcntl.flock, [OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))]

        def fails_once(*args):
            if failures:
                raise failures.pop()
            return real(*args)

        with tempfile.TemporaryDirectory() as temp, patch.object(fcntl, "flock", fails_once):
            folder = Path(temp)
            with self.assertRaises(RuntimeError), publish(folder):
                with self.assertRaisesRegex(PublishBusy, "no file locking"), publish(folder, recover=True):
                    self.fail("Concurrent writer entered")
                raise RuntimeError("interrupted")
            with self.assertRaisesRegex(PublishBusy, "no file locking"), publish(folder, recover=True):
                self.fail("Nobody can tell that the first writer has stopped")

    @unittest.skipIf(os.name == "nt", "flock is POSIX")
    def test_a_file_system_without_locking_still_publishes_and_saves(self):
        import fcntl

        def refusing(code):
            return patch.object(fcntl, "flock", side_effect=OSError(code, os.strerror(code)))

        with tempfile.TemporaryDirectory() as temp:
            song = Path(temp) / "song"
            project.init_song(song, bars=1)
            marker = Path(temp) / ".publishing"
            for code in (errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP):
                with self.subTest(code=code), refusing(code):
                    with publish(Path(temp)):
                        # The marker is all that keeps a second writer out: it is never taken over.
                        with self.assertRaisesRegex(PublishBusy, "no file locking"), publish(Path(temp), recover=True):
                            self.fail("Concurrent writer entered")
                        self.assertTrue(marker.exists())
                    self.assertFalse(marker.exists())
            for code in (errno.ENOSYS, errno.EOPNOTSUPP):
                said = io.StringIO()
                with self.subTest(code=code), refusing(code), contextlib.redirect_stderr(said):
                    with project.song_edit(song):
                        project.save_song(song, project.load_song(song))
                    self.assertIn("no file locking", said.getvalue())
            # Out of locks can pass, and unlike a missing feature it may leave another writer unseen.
            with refusing(errno.ENOLCK), self.assertRaisesRegex(project.SongBusyError, "could not lock"):
                project.save_song(song, project.load_song(song))
            # A lock someone holds, or any other failure, is not a missing feature.
            with refusing(errno.EAGAIN), patch.object(project, "SONG_LOCK_TIMEOUT_S", 0.05):
                with self.assertRaises(PublishBusy), publish(Path(temp)):
                    pass
                with self.assertRaises(project.SongBusyError), project.song_edit(song):
                    pass
            with refusing(errno.EIO):
                with self.assertRaises(PublishBusy), publish(Path(temp)):
                    pass
                with self.assertRaises(OSError), project.song_edit(song):
                    pass


if __name__ == "__main__":
    unittest.main()
