"""Regression tests for bounded child-process calls."""
import subprocess as sp
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import project
import remote


class ChildTimeoutTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calls: list[dict] = []

    def fake_child(self, cmd, **kw):
        """Run a child that hangs, with whatever the caller asked for."""
        self.calls.append(kw)
        return sp.run([sys.executable, "-c", "import time; time.sleep(20)"], **kw)

    def test_git_call_is_bounded(self):
        with patch.object(project, "run_child", self.fake_child), patch.object(project, "GIT_TIMEOUT_S", 1.0):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                project._git(self.root, "status")
        self.assertEqual(self.calls[0]["timeout"], 1.0)
        self.assertIs(self.calls[0]["stdin"], sp.DEVNULL)

    def test_gdrive_call_is_bounded(self):
        with patch.object(remote, "run_child", self.fake_child), patch.object(remote, "GDRIVE_TIMEOUT_S", 1.0):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                remote._gdrive_run("readonly", "search")
        self.assertEqual(self.calls[0]["timeout"], 1.0)

    def test_gdrive_discovery_search_is_bounded(self):
        with patch.object(remote, "run_child", self.fake_child), patch.object(remote, "GDRIVE_TIMEOUT_S", 1.0):
            with self.assertRaises(RuntimeError) as caught:
                remote._discover_via_gdrive()
        self.assertIn("timed out", str(caught.exception))
        self.assertIn("--state-file", str(caught.exception))
        self.assertEqual(self.calls[0]["timeout"], 1.0)

    def test_gdrive_discovery_download_is_bounded(self):
        def fake(cmd, **kw):
            self.calls.append(kw)
            if "search" in cmd:
                return sp.CompletedProcess(cmd, 0, stdout='[{"id": "abc"}]', stderr="")
            return sp.run([sys.executable, "-c", "import time; time.sleep(20)"], **kw)

        with patch.object(remote, "run_child", fake), patch.object(remote, "GDRIVE_TIMEOUT_S", 1.0):
            with self.assertRaises(RuntimeError) as caught:
                remote._discover_via_gdrive()
        self.assertIn("timed out", str(caught.exception))
        self.assertIn("--state-file", str(caught.exception))
        self.assertEqual(self.calls[1]["timeout"], 1.0)


if __name__ == "__main__":
    unittest.main()
