"""Check text and paths are passed as single arguments to configured engines."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colab"))
from engines import midi_models as models


class EngineCommands(unittest.TestCase):
    def test_literal_prompts(self):
        prompt = "A singer's verse & bright strings"
        template = 'renderer --prompt "{prompt}" --output {output}'
        cases = (
            (models.MoonbeamEngine, "MOONBEAM", "midi_generate"),
            (models.NotaGenEngine, "NOTAGEN", "midi_generate"),
            (models.AceMusicFlashEngine, "ACE_FLASH", "generate"),
            (models.StableAudioOpenEngine, "STABLE_AUDIO", "generate"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "audio takes"
            for engine, name, role in cases:
                with self.subTest(engine=name), patch.dict(os.environ, {f"PAWMUSIC_{name}_CMD": template}):
                    with patch.object(models.sp, "run") as run:
                        result = engine().run(role, {"prompt": prompt}, [], folder)
                    argv = ["renderer", "--prompt", prompt, "--output", str(result[0]["path"])]
                    run.assert_called_once_with(argv, check=True)


if __name__ == "__main__":
    unittest.main()
