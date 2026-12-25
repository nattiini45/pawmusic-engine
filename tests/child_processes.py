"""Scoped process settings, with a real console-state probe on Windows."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
import child_process


class ChildProcesses(unittest.TestCase):
    def test_scoped(self):
        helper = ROOT / "integrations/minimax-code/miniapp/node/pawmusic_helper.py"
        if helper.exists():  # the Studio bridge is not part of the public engine
            self.assertNotIn("Popen.__init__", helper.read_text(encoding="utf-8"))
        with patch.dict(os.environ, PAWMUSIC_STUDIO_CHILD="0"), patch.object(subprocess, "run") as run:
            child_process.run_child(["fixture"], check=True)
            run.assert_called_once_with(["fixture"], check=True)

    def test_system_tools_are_named_by_full_path(self):
        with tempfile.TemporaryDirectory() as windows:
            tool = Path(windows) / "System32" / "taskkill.exe"
            tool.parent.mkdir()
            tool.write_text("inert", encoding="utf-8")
            with patch.dict(os.environ, SystemRoot=windows):
                self.assertEqual(child_process.system_tool("taskkill.exe"), str(tool))
        for root in ("", "relative", windows):
            with patch.dict(os.environ, SystemRoot=root):
                self.assertEqual(child_process.system_tool("taskkill.exe"),
                                 str(Path("C:/Windows") / "System32" / "taskkill.exe"))
        for source in ("Tools/vst_host.py", "Tools/ai_master.py", "colab/engines/midi_models.py"):
            self.assertNotIn('["taskkill"', (ROOT / source).read_text(encoding="utf-8"), source)

    def test_hidden_console_and_tunnel(self):
        with patch.dict(os.environ, PAWMUSIC_STUDIO_CHILD="1"):
            probe = ("import ctypes; print(bool(ctypes.windll.kernel32.GetConsoleWindow()))"
                     if os.name == "nt" else "import sys; print(sys.stdout.isatty())")
            command = [sys.executable, "-c", probe]
            child = child_process.run_child(command, capture_output=True, text=True, check=True)
            self.assertEqual(child.stdout.strip(), "False")
            if os.name != "nt":
                with patch.object(subprocess, "Popen") as popen:
                    child_process.open_child(["fixture"], start_new_session=True)
                    popen.assert_called_once_with(["fixture"], start_new_session=True)
                return
            with patch.object(subprocess, "Popen") as popen:
                child_process.open_child(["fixture"], creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
            opts = popen.call_args.kwargs
            self.assertEqual(opts["creationflags"], subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP)
            self.assertTrue(opts["startupinfo"].dwFlags & subprocess.STARTF_USESHOWWINDOW)
            self.assertEqual(opts["startupinfo"].wShowWindow, subprocess.SW_HIDE)


if __name__ == "__main__":
    unittest.main()
