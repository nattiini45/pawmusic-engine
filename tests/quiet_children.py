"""No Windows console window may appear for a process the Studio starts.

The guard reads the engine and the bridge and fails on any direct subprocess
launch that neither goes through Tools/child_process.py nor passes the
hidden-window flag itself. The runtime checks prove the flag really reaches
the operating system call at each site this change touched.
"""

import ast
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
sys.path.insert(0, str(ROOT / "colab"))

from engines import basic_pitch_engine as pitch
from engines import midi_models as models

LAUNCHERS = {"run", "Popen", "call", "check_call", "check_output"}
MODULES = {"subprocess", "sp"}
SCOPE = [
    *sorted((ROOT / "Tools").glob("*.py")),
    *sorted((ROOT / "colab/engines").glob("*.py")),
    # the Studio bridge, which is not part of the public engine
    *(ROOT / "integrations/minimax-code/miniapp/node").glob("pawmusic_helper.py"),
]
# One entry per launch site that is deliberately not flagged, each with its reason.
ALLOWED = {
    ("Tools/child_process.py", "run_child"): "the policy module itself is where the flag is added",
    ("Tools/child_process.py", "open_child"): "the policy module itself is where the flag is added",
    ("Tools/paw.py", "main"): "interactive `paw session` starts the node connector, and commands.discover() never compiles that group, so the Studio bridge cannot reach it",
}


def _flagged_names(tree, source):
    """Names assigned a value whose source mentions the hidden-window flag."""
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if "CREATE_NO_WINDOW" in (ast.get_source_segment(source, node.value) or ""):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    for node in ast.walk(tree):
        # a local helper that returns the flag counts as passing it explicitly
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and "CREATE_NO_WINDOW" in (ast.get_source_segment(source, node) or ""):
            names.add(node.name)
    return names


def _launch_sites(path):
    """Yield (line, enclosing function, hidden) for every direct subprocess launch."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    flagged = _flagged_names(tree, source)
    functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for node in ast.walk(tree):
        func = node.func if isinstance(node, ast.Call) else None
        if not isinstance(func, ast.Attribute) or func.attr not in LAUNCHERS:
            continue
        if not isinstance(func.value, ast.Name) or func.value.id not in MODULES:
            continue
        hidden = False
        for kw in node.keywords:
            text = ast.get_source_segment(source, kw.value) or ""
            if kw.arg == "creationflags" and (
                "CREATE_NO_WINDOW" in text or set(re.findall(r"[A-Za-z_]\w*", text)) & flagged
            ):
                hidden = True
            if kw.arg is None and isinstance(kw.value, ast.Name) and kw.value.id in flagged:
                hidden = True
        inside = [f for f in functions if f.lineno <= node.lineno <= (f.end_lineno or f.lineno)]
        scope = min(inside, key=lambda f: f.end_lineno - f.lineno).name if inside else ""
        yield node.lineno, scope, hidden


class NoConsoleWindow(unittest.TestCase):
    def test_every_launch_is_hidden(self):
        problems = []
        for path in SCOPE:
            rel = path.relative_to(ROOT).as_posix()
            for line, scope, hidden in _launch_sites(path):
                if hidden or (rel, scope) in ALLOWED:
                    continue
                problems.append(f"{rel}:{line} in {scope or '<module>'} starts a process without CREATE_NO_WINDOW")
        self.assertEqual(problems, [])


@unittest.skipUnless(os.name == "nt", "the hidden-window flag only exists on Windows")
class StudioChildLaunches(unittest.TestCase):
    def _child(self):
        proc = MagicMock()
        proc.poll.return_value = 0
        proc.returncode = 0
        proc.wait.return_value = 0
        proc.communicate.return_value = ('{"note_count": 3}\n', "")
        proc.__enter__.return_value = proc
        return proc

    def _flags(self, popen):
        return popen.call_args.kwargs.get("creationflags", 0)

    def _runtime(self, folder):
        program = Path(folder) / "renderer.exe"
        shutil.copy(sys.executable, program)
        return program

    def test_model_runtime_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"PAWMUSIC_MOONBEAM_CMD": str(self._runtime(tmp)), "PAWMUSIC_STUDIO_CHILD": "1"}
            with patch.dict(os.environ, env), patch("subprocess.Popen") as popen, \
                    patch.object(models, "_start_in_job", return_value=None):
                popen.return_value = self._child()
                models.MoonbeamEngine().run("midi_generate", {}, [], Path(tmp))
        flags = self._flags(popen)
        self.assertTrue(flags & subprocess.CREATE_NO_WINDOW)
        self.assertTrue(flags & subprocess.CREATE_NEW_PROCESS_GROUP)

    def test_basic_pitch_interpreter(self):
        engine = pitch.BasicPitchEngine()
        env = {"PAWMUSIC_BASIC_PITCH_PYTHON": sys.executable, "PAWMUSIC_STUDIO_CHILD": "1"}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, env), patch("subprocess.Popen") as popen:
            popen.return_value = self._child()
            engine.load(Path(tmp), "cpu")
            probe = self._flags(popen)
            engine.run("transcribe", {}, [Path(tmp) / "take.wav"], Path(tmp))
            transcribe = self._flags(popen)
        for flags in (probe, transcribe):
            self.assertTrue(flags & subprocess.CREATE_NO_WINDOW)

    def test_lmms_keeps_its_window(self):
        rack = types.ModuleType("rack")
        rack.D, rack.S, rack.X = ROOT, 48000, ROOT
        rack.lm, rack.cfg = Path("C:/LMMS/lmms.exe"), "pawmusic.cfg"
        rack.config = lambda: None
        for name in ("bounce", "instrument", "midi", "session", "vst"):
            setattr(rack, name, lambda *args, **kwargs: None)
        argv = ["studio.py", "open", "session.mmp"]
        with patch.dict(sys.modules, {"rack": rack}), patch.dict(os.environ, PAWMUSIC_STUDIO_CHILD="1"), \
                patch.object(sys, "argv", argv), patch("subprocess.Popen") as popen:
            popen.return_value = self._child()
            runpy.run_path(str(ROOT / "Tools/studio.py"), run_name="__main__")
        self.assertTrue(self._flags(popen) & subprocess.CREATE_NO_WINDOW)
        # The editor is a GUI application: no hidden startup info, or its window would vanish too.
        self.assertNotIn("startupinfo", popen.call_args.kwargs)

    def test_own_terminal_keeps_the_console(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"PAWMUSIC_MOONBEAM_CMD": str(self._runtime(tmp)), "PAWMUSIC_STUDIO_CHILD": "0"}
            with patch.dict(os.environ, env), patch("subprocess.Popen") as popen, \
                    patch.object(models, "_start_in_job", return_value=None):
                popen.return_value = self._child()
                models.MoonbeamEngine().run("midi_generate", {}, [], Path(tmp))
        flags = self._flags(popen)
        self.assertFalse(flags & subprocess.CREATE_NO_WINDOW)
        self.assertTrue(flags & subprocess.CREATE_NEW_PROCESS_GROUP)


if __name__ == "__main__":
    unittest.main()
