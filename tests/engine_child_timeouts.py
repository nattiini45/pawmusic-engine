"""Regression tests for bounded child-process calls."""
import os
import signal
import subprocess as sp
import sys
import tempfile
import time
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
        (self.root / ".git").mkdir()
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


ROOT = Path(__file__).resolve().parents[1]
MODEL = """#!{python}
import os, sys, time
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pid"), "w") as handle:
    handle.write(str(os.getpid()))
time.sleep(30)
"""
CALLERS = {
    "sonicmaster": """
import ai_master
ai_master._run_command(f"{model} {{input}} {{output}}", here / "in.wav", here / "out.wav", "x", here)
""",
    # the Colab worker runs each job on a daemon thread while its server holds the main thread
    "colab worker": """
import threading, time
from engines import midi_models
threading.Thread(target=midi_models._run_program, args=(str(model), ("--quiet",), here), daemon=True).start()
time.sleep(30)
""",
}


@unittest.skipIf(os.name == "nt", "Ctrl+C reaches a process group only on POSIX; Windows uses a job object")
class InterruptTests(unittest.TestCase):
    def running(self, pid):
        try:
            os.kill(pid, 0)
            with open(f"/proc/{pid}/stat", encoding="utf-8") as handle:
                return handle.read().rsplit(") ", 1)[1][0] != "Z"
        except FileNotFoundError:
            return not Path("/proc").is_dir()
        except ProcessLookupError:
            return False

    def test_ctrl_c_stops_a_running_model(self):
        for name, body in CALLERS.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                here = Path(tmp).resolve()
                model = here / "model"
                model.write_text(MODEL.format(python=sys.executable), encoding="utf-8")
                model.chmod(0o755)
                (here / "call.py").write_text(
                    "import sys\nfrom pathlib import Path\n"
                    f"sys.path[:0] = [{str(ROOT / 'Tools')!r}, {str(ROOT / 'colab')!r}]\n"
                    f"here, model = Path({str(here)!r}), Path({str(model)!r})\n" + body, encoding="utf-8")
                # its own session stands in for the terminal's foreground group
                caller = sp.Popen([sys.executable, "-B", str(here / "call.py")], start_new_session=True,
                                  stdout=sp.DEVNULL, stderr=sp.DEVNULL)
                self.addCleanup(caller.kill)
                pid_file = here / "model.pid"
                deadline = time.monotonic() + 20
                while not (pid_file.is_file() and pid_file.read_text(encoding="utf-8")) and time.monotonic() < deadline:
                    time.sleep(0.05)
                pid = int(pid_file.read_text(encoding="utf-8"))
                try:
                    os.killpg(caller.pid, signal.SIGINT)
                    caller.wait(timeout=20)
                    deadline = time.monotonic() + 5
                    while self.running(pid) and time.monotonic() < deadline:
                        time.sleep(0.05)
                    self.assertFalse(self.running(pid), "the model kept running")
                finally:
                    if self.running(pid):
                        os.kill(pid, signal.SIGKILL)


if __name__ == "__main__":
    unittest.main()
