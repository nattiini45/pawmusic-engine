"""No request value reaches a model runtime's arguments or its environment."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colab"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import ai_master
from engines import midi_models

PAYLOADS = (
    "-cprint(12345)",
    "-c print(12345)",
    "--require=mod.js",
    "-EncodedCommand ZWNobyBwcw==",
    "git -c alias.z=!calc z",
    'cmd /c echo PWNED_PS > "' + str(Path("marker.txt")) + '"',
    "drums & calc\nsecond line",
)


class SonicMasterCommand(unittest.TestCase):
    def test_a_prompt_may_match_a_word_of_the_configured_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp).resolve()
            template = f'"{sys.executable}" -c pass {{input}} {{output}} --preset warm {{prompt}}'
            ai_master._run_command(template, here / "in.wav", here / "out.wav", "warm", here)


    def test_a_model_prompt_may_match_a_fixed_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp).resolve()
            midi_models._run_program(
                sys.executable, ("--", "{prompt}", "--output", "{output}", "pass"), here,
                paths={"output": str(here / "out.wav")}, prompt="pass", timeout=30,
            )


    def test_a_program_and_song_in_ordinary_windows_folders_run(self):
        if os.name == "nt":
            self.skipTest("a script stands in for the program")
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp).resolve() / "Program Files (x86)" / "Don't Stop & Go"
            here.mkdir(parents=True)
            program = here / "sonic"
            program.write_text(
                f"#!{sys.executable}\nimport sys\nopen(sys.argv[2], 'w').write(sys.argv[1])\n", encoding="utf-8")
            program.chmod(0o755)
            source, out = here / "in (take 2).wav", here / "out.wav"
            ai_master._run_command(f'"{program}" {{input}} {{output}}', source, out, "p", here)
            self.assertEqual(out.read_text(encoding="utf-8"), str(source))


class JobObject(unittest.TestCase):
    def test_a_job_that_cannot_take_the_child_is_closed(self):
        for module in (ai_master, midi_models):
            for failing in ("SetInformationJobObject", "AssignProcessToJobObject"):
                kernel = MagicMock()
                kernel.CreateJobObjectW.return_value = 7
                getattr(kernel, failing).return_value = 0
                with self.subTest(module=module.__name__, failing=failing), \
                        patch("ctypes.WinDLL", return_value=kernel, create=True):
                    self.assertIsNone(module._windows_job(MagicMock(_handle=1)))
                    kernel.CloseHandle.assert_called_once_with(7)


class StartInJob(unittest.TestCase):
    def test_a_child_outside_a_job_never_runs(self):
        for module in (ai_master, midi_models):
            child = MagicMock()
            with self.subTest(module=module.__name__), patch.object(module, "_windows_job", lambda process: None), \
                    patch.object(module, "_resume") as resume:
                with self.assertRaises(OSError):
                    module._start_in_job(child)
                resume.assert_not_called()
                child.kill.assert_called_once_with()
                child.wait.assert_called_once_with()

    def test_a_child_that_cannot_resume_is_reaped_and_its_job_closed(self):
        for module in (ai_master, midi_models):
            child = MagicMock()
            with self.subTest(module=module.__name__), patch.object(module, "_windows_job", lambda process: 7), \
                    patch.object(module, "_resume", side_effect=OSError("no")), \
                    patch.object(module, "_close_job") as close:
                with self.assertRaises(OSError):
                    module._start_in_job(child)
                child.wait.assert_called_once_with()
                close.assert_called_once_with(7)


class Program(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.out = self.work / "out.wav"
        self.marker = self.root / "marker.txt"
        self.arguments = ("--prompt-file", "{prompt}", "--output", "{output}")
        self.runtime = self._executable("acemusic")
        self.batch = self.root / "run.bat"
        self.batch.write_text("@echo off\r\necho %* > \"%~dp0args.txt\"\r\n", encoding="utf-8")
        self.notes = self.root / "notes.txt"
        self.notes.write_text("inert", encoding="utf-8")

    def _executable(self, name):
        path = self.root / (name + (".exe" if os.name == "nt" else ""))
        if os.name == "nt":
            shutil.copy(sys.executable, path)
        else:
            path.write_text("#!/bin/sh\n", encoding="utf-8")
            path.chmod(0o755)
        return path

    def _run(self, program, prompt, arguments=None):
        """Run the program for real and report the argv the engine built."""
        real = subprocess.Popen
        calls = []

        class Recorder:
            def __init__(self, argv, **kwargs):
                calls.append(list(argv))
                self.proc = real(argv, **kwargs)
                self.pid = self.proc.pid
                self._handle = getattr(self.proc, "_handle", None)

            def wait(self, timeout=None):
                return self.proc.wait(timeout=timeout)

            def kill(self):
                self.proc.kill()

        with patch.object(midi_models.sp, "Popen", Recorder):
            try:
                midi_models._run_program(
                    str(program), arguments or self.arguments, self.work,
                    paths={"output": str(self.out)}, prompt=prompt,
                )
            except subprocess.CalledProcessError:
                pass
        return calls[0], None

    def test_a_prompt_reaches_the_program_only_as_a_file(self):
        for payload in PAYLOADS:
            with self.subTest(payload=payload):
                argv, _ = self._run(self.runtime, payload)
                self.assertNotIn(payload, argv)
                self.assertEqual(argv[1], "--prompt-file")
                prompt_file = Path(argv[2])
                self.assertTrue(prompt_file.is_absolute())
                self.assertTrue(prompt_file.is_file())
                self.assertEqual(prompt_file.read_text(encoding="utf-8"), payload)

    def test_the_program_executes_nothing(self):
        programs = [self.runtime]
        pythonw = Path(sys.executable).with_name("pythonw.exe")
        if pythonw.is_file():
            programs.append(pythonw)
        powershell = Path(os.environ.get("SystemRoot", "C:\\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if os.name == "nt" and powershell.is_file():
            renamed = self.root / "powershell.exe.exe"
            shutil.copy(powershell, renamed)
            programs.append(renamed)
        for program in programs:
            for payload in PAYLOADS:
                with self.subTest(program=program.name, payload=payload):
                    argv, _ = self._run(program, payload)
                    self.assertNotIn(payload, argv)
                    self.assertFalse(self.marker.exists())

    def test_a_relative_work_folder_is_passed_as_absolute_paths(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        self.work, self.out = Path("relative"), Path("relative") / "out.wav"
        self.work.mkdir()
        argv, _ = self._run(self.runtime, "p")
        for argument in argv[1:]:
            if not argument.startswith("--"):
                self.assertTrue(os.path.isabs(argument), argument)

    def test_arguments_must_be_literals_or_generated_paths(self):
        with patch.object(midi_models.sp, "run") as run:
            with self.assertRaises(ValueError):
                midi_models._run_program(str(self.runtime), ("{prompt}",), self.work, prompt="p")
            with self.assertRaises(ValueError):
                midi_models._run_program(str(self.runtime), ("--prompt-file", "{missing}"), self.work, prompt="p")
            run.assert_not_called()

    def test_a_program_that_waits_is_stopped_with_its_children(self):
        script = (
            "import subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            "time.sleep(30)\n"
        )
        started = time.monotonic()
        with self.assertRaises(ValueError) as caught:
            midi_models._run_program(
                sys.executable, ("--", "{prompt}", "--output", "{output}"), self.work,
                paths={"output": str(self.out)}, prompt=script, timeout=1,
            )
        self.assertLess(time.monotonic() - started, 10)
        self.assertIn("1 seconds", str(caught.exception))

    def test_a_legitimate_path_still_works(self):
        folder = self.work / "Caf\u00e9 na\u00efve \u65e5\u672c\u8a9e"
        folder.mkdir()
        target = folder / "out.wav"
        calls = []

        class Recorder:
            def __init__(self, argv, **kwargs):
                calls.append(list(argv))
                self.pid = 1

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        with patch.object(midi_models.sp, "Popen", Recorder), patch.object(midi_models, "_stop_group"), \
                patch.object(midi_models, "_resume"):
            midi_models._run_program(
                str(self.runtime), self.arguments, self.work,
                paths={"output": str(target)}, prompt="p",
            )
        self.assertEqual(calls[0][-1], str(target))

    def test_a_detached_grandchild_does_not_escape(self):
        marker = self.root / "grandchild.txt"
        grandchild = self.root / "grandchild.py"
        grandchild.write_text(
            "import pathlib, sys, time\ntime.sleep(6)\npathlib.Path(sys.argv[1]).write_text('x')\n",
            encoding="utf-8",
        )
        middle = self.root / "middle.py"
        middle.write_text(
            "import subprocess, sys\nsubprocess.Popen([sys.executable, sys.argv[1], sys.argv[2]])\n",
            encoding="utf-8",
        )
        wrapper = self.root / "wrapper.py"
        wrapper.write_text(
            "import subprocess, sys, time\nsubprocess.Popen([sys.executable, sys.argv[1], sys.argv[2], sys.argv[3]])\ntime.sleep(30)\n",
            encoding="utf-8",
        )
        prompt = (
            "import subprocess, sys, time\n"
            f"subprocess.Popen([sys.executable, r'{wrapper}', r'{middle}', r'{grandchild}', r'{marker}'])\n"
            "time.sleep(30)\n"
        )
        with self.assertRaises(ValueError):
            midi_models._run_program(
                sys.executable, ("--", "{prompt}", "--output", "{output}"), self.work,
                paths={"output": str(self.out)}, prompt=prompt, timeout=2,
            )
        time.sleep(9)
        self.assertFalse(marker.exists())

    def test_a_successful_run_leaves_nothing_behind(self):
        marker = self.root / "background.txt"
        background = self.root / "background.py"
        background.write_text(
            "import pathlib, sys, time\ntime.sleep(5)\npathlib.Path(sys.argv[1]).write_text('x')\n",
            encoding="utf-8",
        )
        prompt = f"import subprocess, sys\nsubprocess.Popen([sys.executable, r'{background}', r'{marker}'])\n"
        midi_models._run_program(
            sys.executable, ("--", "{prompt}", "--output", "{output}"), self.work,
            paths={"output": str(self.out)}, prompt=prompt, timeout=30,
        )
        time.sleep(8)
        self.assertFalse(marker.exists())

    def test_a_child_started_before_the_job_exists_is_still_stopped(self):
        if os.name != "nt":
            self.skipTest("the job object is the Windows path")
        marker = self.root / "early.txt"
        child = self.root / "early.py"
        child.write_text(f"import pathlib, time\ntime.sleep(6)\npathlib.Path(r'{marker}').write_text('x')\n", encoding="utf-8")
        prompt = f"import subprocess, sys\nsubprocess.Popen([sys.executable, r'{child}'])\n"
        real = midi_models._windows_job

        def late(process):
            time.sleep(3)
            return real(process)

        with patch.object(midi_models, "_windows_job", late):
            midi_models._run_program(
                sys.executable, ("--", "{prompt}", "--output", "{output}"), self.work,
                paths={"output": str(self.out)}, prompt=prompt, timeout=30,
            )
        time.sleep(8)
        self.assertFalse(marker.exists())

    def test_a_kill_that_cannot_reach_the_tree_says_so(self):
        if os.name != "nt":
            self.skipTest("the job object is the Windows path")
        prompt = "import time\ntime.sleep(30)\n"
        real = midi_models._kill_tree
        with patch.object(midi_models, "_kill_tree", lambda process, job: real(process, None)), \
                patch.object(midi_models, "_run_hidden", side_effect=OSError("no taskkill")):
            with self.assertRaises(ValueError) as caught:
                midi_models._run_program(
                    sys.executable, ("--", "{prompt}", "--output", "{output}"), self.work,
                    paths={"output": str(self.out)}, prompt=prompt, timeout=1,
                )
        self.assertIn("may still be running", str(caught.exception))

    def test_windows_rejects_batch_extensions_even_with_binary_header(self):
        for suffix in (".bat", ".CMD"):
            program = self.root / ("wrapper" + suffix)
            program.write_bytes(b"MZ")
            self.assertFalse(midi_models._is_windows_executable(str(program)))

    def test_a_script_is_not_a_program(self):
        for program in (self.batch, self.notes):
            with self.subTest(program=program.name), patch.object(midi_models.sp, "run") as run:
                with self.assertRaises(ValueError) as caught:
                    midi_models._run_program(
                        str(program), self.arguments, self.work,
                        paths={"output": str(self.out)}, prompt="p",
                    )
                self.assertIn("executable", str(caught.exception))
                run.assert_not_called()

    def test_a_generated_path_cannot_span_lines(self):
        for char in ("\n", "\r"):
            target = self.work / ("out" + char + ".wav")
            with self.subTest(char=char), patch.object(midi_models, "_open_child") as spawn:
                with self.assertRaises(ValueError) as caught:
                    midi_models._run_program(
                        str(self.runtime), self.arguments, self.work,
                        paths={"output": str(target)}, prompt="p",
                    )
                self.assertIn(repr(str(target)), str(caught.exception))
                spawn.assert_not_called()

    def test_ordinary_windows_paths_reach_the_program_whole(self):
        folder = self.root / "Program Files (x86)" / "O'Brien & Co $1; 50% {off}!"
        folder.mkdir(parents=True)
        out = folder / "out (final).wav"
        echo = "import sys\nopen(sys.argv[-1], 'w', encoding='utf-8').write(sys.argv[-1])\n"
        midi_models._run_program(
            sys.executable, ("--", "{prompt}", "--output", "{output}"), folder,
            paths={"output": str(out)}, prompt=echo, timeout=30,
        )
        self.assertEqual(out.read_text(encoding="utf-8"), str(out))

    def test_a_program_in_program_files_runs(self):
        if os.name == "nt":
            self.skipTest("a script stands in for the program")
        folder = self.root / "Program Files (x86)" / "Bob's models"
        folder.mkdir(parents=True)
        program = folder / "model"
        program.write_text(
            f"#!{sys.executable}\nimport sys\nopen(sys.argv[-1], 'w').write('ran')\n", encoding="utf-8")
        program.chmod(0o755)
        for setting in (str(program), f'"{program}"'):
            out = folder / "out.wav"
            out.unlink(missing_ok=True)
            midi_models._run_program(setting, self.arguments, folder, paths={"output": str(out)}, prompt="p")
            self.assertEqual(out.read_text(encoding="utf-8"), "ran")

    def test_a_stream_is_not_a_program(self):
        if os.name != "nt":
            self.skipTest("alternate data streams exist on Windows only")
        stream = str(self.notes) + ":evil.exe"
        with open(stream, "wb") as handle:
            handle.write(b"inert")
        with self.subTest(program=stream), patch.object(midi_models.sp, "run") as run:
            with self.assertRaises(ValueError):
                midi_models._run_program(
                    stream, self.arguments, self.work,
                    paths={"output": str(self.out)}, prompt="p",
                )
            run.assert_not_called()

    def test_the_setting_is_only_a_program_path(self):
        for program in (
            f"{sys.executable} -cprint(12345)",
            str(self.root / "missing.exe"),
            "renderer",
            "\\\\server\\share\\acemusic.exe",
        ):
            with self.subTest(program=program), patch.object(midi_models.sp, "run") as run:
                with self.assertRaises(ValueError):
                    midi_models._run_program(
                        program, self.arguments, self.work,
                        paths={"output": str(self.out)}, prompt="p",
                    )
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
