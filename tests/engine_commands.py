"""Check request values reach a configured engine as files, never as arguments."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colab"))
from engines import midi_models as models


class EngineCommands(unittest.TestCase):
    def test_values_reach_the_program_as_files(self):
        prompt = "A singer's verse & bright strings"
        cases = (
            (models.MoonbeamEngine, "MOONBEAM", "midi_generate", ["--prompt-file", "--bpm-file", "--output"]),
            (models.NotaGenEngine, "NOTAGEN", "midi_generate", ["--prompt-file", "--output"]),
            (models.AceMusicFlashEngine, "ACE_FLASH", "generate", ["--prompt-file", "--output"]),
            (models.StableAudioOpenEngine, "STABLE_AUDIO", "generate", ["--prompt-file", "--output"]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "audio takes"
            program = Path(tmp) / ("renderer.exe" if os.name == "nt" else "renderer")
            if os.name == "nt":
                shutil.copy(sys.executable, program)
            else:
                program.write_text("#!/bin/sh\n", encoding="utf-8")
                program.chmod(0o755)
            for engine, name, role, options in cases:
                calls = []

                class Recorder:
                    def __init__(self, argv, **kwargs):
                        calls.append(list(argv))
                        self.pid = 1

                    def wait(self, timeout=None):
                        return 0

                    def kill(self):
                        pass

                with self.subTest(engine=name), patch.dict(os.environ, {f"PAWMUSIC_{name}_CMD": str(program)}):
                    with patch.object(models.sp, "Popen", Recorder), patch.object(models, "_stop_group"):
                        result = engine().run(role, {"prompt": prompt}, [], folder)
                    argv = calls[0]
                    self.assertEqual(argv[0], str(program))
                    self.assertEqual(argv[1::2], options)
                    paths = argv[2::2]
                    for path in paths:
                        self.assertTrue(os.path.isabs(path))
                    self.assertEqual(Path(paths[0]).read_text(encoding="utf-8"), prompt)
                    self.assertNotIn(prompt, argv)
                    self.assertEqual(paths[-1], str(result[0]["path"]))


if __name__ == "__main__":
    unittest.main()
