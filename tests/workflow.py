"""Offline workflow smoke tests. Never download weights or start inference."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "workflows/open-weight-models"
sys.path.insert(0, str(ROOT))
import render


class Workflow(unittest.TestCase):
    def test_release(self):
        asset = json.loads((ROOT / "models.json").read_bytes())["models"][0]["release_asset"]
        self.assertEqual(asset["sha256"], "659076e33e4ad7165b4901320e794340a2f17c755e39a615d8f9533a46db069f")
        setup = (ROOT / "setup.py").read_text(encoding="utf-8")
        for field in ("url", "sha256"):
            self.assertIn(asset[field], setup)

    def test_integrity(self):
        lines = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 10)
        for line in lines:
            expected, path = line.split("  ")
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected, path)

    def test_filters(self):
        with patch.object(render, "batch") as batch:
            with self.assertRaises(ValueError):
                render.main(["--model", "A", "Y11"])
            batch.assert_not_called()
            render.main([])
            self.assertEqual([len(c.args[0]) for c in batch.call_args_list], [9, 9])


if __name__ == "__main__":
    unittest.main()
