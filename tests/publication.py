"""Portable crash recovery with an actual abruptly terminated publisher."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "Tools"
sys.path.insert(0, str(TOOLS))
import daw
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


if __name__ == "__main__":
    unittest.main()
