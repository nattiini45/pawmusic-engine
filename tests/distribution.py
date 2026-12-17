"""Offline safety checks. No runner, network, DAW or installed libraries required."""

import hashlib
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
import studio_dist as dist  # ty: ignore[unresolved-import]  # Tools on sys.path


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

    def test_existing_rack(self):
        rack = self.base / ".runtime"
        rack.mkdir()
        with self.assertRaises(FileExistsError):
            dist.ensure_fresh(self.base)
        self.assertTrue(rack.is_dir())


if __name__ == "__main__":
    unittest.main()
