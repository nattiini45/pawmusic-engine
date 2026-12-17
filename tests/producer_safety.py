"""Regressions for destructive init, stale mix exports and false shutdown success."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import daw
import project
import remote


class ProducerSafety(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_init(self):
        for name in ("memory.md", ".gitignore", "takes"):
            folder = self.root / name.replace(".", "_")
            folder.mkdir()
            (folder / name).write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                project.init_song(folder)
            self.assertEqual(list(folder.iterdir()), [folder / name])
            self.assertEqual((folder / name).read_bytes(), b"keep")

    def test_export(self):
        root = self.root
        project.init_song(root, bars=1)
        for tid in ("bass", "lead"):
            src = f"stems/{tid}.wav"
            sf.write(root / src, np.sin(np.arange(4800) * 0.1) * 0.1, 48000)
            project.add_track(root, tid, "stem", src, sends={"room" if tid == "lead" else "hall": -12})
        for muted in (False, True):
            project.update_track(root, "lead", mute=muted)
            daw.render_song(root, tag="latest", encode_flac=False, measure_loudness=False)
            mmp = daw.export_mmp(root, root / "cue.mmp")
            archive = daw.export_dawproject(root, root / "cue.dawproject")
            expected = {"bass", "return_hall"}
            if not muted:
                expected.update({"lead", "return_room"})
            with self.subTest(muted=muted, export="mmp"):
                self.assertEqual({tr.get("name") for tr in ET.parse(mmp).iter("track")}, expected)
            with self.subTest(muted=muted, export="dawproject"), zipfile.ZipFile(archive) as z:
                audio = {n for n in z.namelist() if n.startswith("audio/")}
                self.assertEqual(audio, {f"audio/{tid}.wav" for tid in expected})
                xml = ET.fromstring(z.read("project.xml"))
                self.assertEqual({el.get("path") for el in xml.findall(".//Audio/File")}, audio)

    def test_stop(self):
        path = self.root / "state.json"
        path.write_text(json.dumps({"session": "demo", "status": "running"}), encoding="utf-8")
        args = ["--state-file", str(path), "stop"]
        with patch.object(remote, "_client_from_args", side_effect=ConnectionError("offline")), \
                patch.object(remote, "_run_colab") as cli, contextlib.redirect_stdout(io.StringIO()):
            cli.return_value = subprocess.CompletedProcess([], 1, "", "failed")
            self.assertNotEqual(remote.main(args), 0)
            state = json.loads(path.read_bytes())
            self.assertEqual(state["status"], "stop_failed")
            self.assertEqual(state["session"], "demo")
            cli.return_value = subprocess.CompletedProcess([], 0, "released", "")
            self.assertEqual(remote.main(args), 0)
            self.assertEqual(json.loads(path.read_bytes())["status"], "stopped")

    def test_timeout_and_keep_vm(self):
        path = self.root / "state.json"
        path.write_text(json.dumps({"session": "demo", "status": "running"}), encoding="utf-8")
        args = ["--state-file", str(path), "stop"]
        with patch.object(remote, "_client_from_args") as worker, patch.object(remote, "_run_colab") as cli:
            worker.return_value.shutdown.return_value = {"status": "shutting_down"}
            self.assertEqual(remote.main(args + ["--keep-vm"]), 0)
            cli.assert_not_called()
            self.assertEqual(json.loads(path.read_bytes())["status"], "vm_kept")
            cli.side_effect = subprocess.TimeoutExpired("colab", 60)
            self.assertNotEqual(remote.main(args), 0)
            self.assertEqual(json.loads(path.read_bytes())["status"], "stop_failed")

    def test_bootstrap_cleanup(self):
        for existing in (False, True):
            state = self.root / f"state-{existing}.json"
            def run(binary, cmd, *args, **kwargs):
                if cmd == "exec":
                    raise RuntimeError("upload failed")
                return subprocess.CompletedProcess([], 0, "demo T4" if existing else "", "")
            with patch.object(remote, "_run_colab", side_effect=run) as cli:
                with self.assertRaisesRegex(RuntimeError, "upload failed"):
                    remote.start_colab_session(session="demo", state_file=state)
                self.assertEqual([c.args[1] for c in cli.call_args_list].count("stop"), int(not existing))

    def test_wrong_session(self):
        path = self.root / "state.json"
        path.write_text(json.dumps({"session": "other", "status": "running"}), encoding="utf-8")
        with patch.object(remote, "_client_from_args", side_effect=ConnectionError), patch.object(remote, "_run_colab") as cli:
            cli.return_value = subprocess.CompletedProcess([], 0, "", "")
            with self.assertRaises(ValueError):
                remote.main(["--state-file", str(path), "stop", "--session", "demo"])
            cli.assert_not_called()


if __name__ == "__main__":
    unittest.main()
