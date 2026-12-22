"""Regression coverage for MIDI assets, session edits and automation."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mido

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Tools"), str(ROOT / "integrations/minimax-code/miniapp/node")]
import ingest
import midi_ops as midi
import pawmusic_helper as helper
import project


class EditSafety(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = dict(engine=str(ROOT), song=temp.name, track="a")
        self.path = self.root / "midi/a.mid"
        project.save_song(self.root, project.default_song("test", bars=1))
        midi.write_midi(midi.MidiDocument(960, 120, (4, 4), [
            midi.Note(.25, .75, 48, 90), midi.Note(2, 1.25, 72, 85)
        ], [midi.ControlEvent(0, "program_change", 0, program=23)]), self.path)
        project.add_track(self.root, "a", "midi", "midi/a.mid")
        self.before = self.path.read_bytes()

    def test_roundtrip(self):
        copy = self.root / "copy.mid"
        midi.from_json(midi.to_json_dict(self.path), copy)
        self.assertEqual(midi.read_midi(copy), midi.read_midi(self.path))

    def test_transpose_preserves_timing(self):
        mid = mido.MidiFile()
        mid.tracks.append(mido.MidiTrack([
            mido.MetaMessage("set_tempo", tempo=500000),
            mido.Message("note_on", note=60),
            mido.MetaMessage("set_tempo", time=480, tempo=1000000),
            mido.Message("note_off", note=60, time=480),
            mido.MetaMessage("end_of_track", time=360),
        ]))
        mid.save(self.path)
        midi.transpose_midi(self.path, self.path, 1, to_bar=.25)
        actual = mido.MidiFile(self.path)
        self.assertEqual([msg.note for msg in actual.tracks[0] if not msg.is_meta], [61, 61])
        self.assertEqual(actual.length, mid.length)
        info = midi.inspect_midi(self.path)
        self.assertEqual(info["seconds"], mid.length)
        self.assertEqual(info["bpm"], 120)
        self.assertEqual(info["total_beats"], 2.75)

    def test_split(self):
        sibling = self.path.with_name("a_treble.mid")
        sibling.write_bytes(self.before)
        project.add_track(self.root, "protected", "midi", "midi/a_treble.mid")
        project.lock_track(self.root, "protected")
        helper.cmd_midi_ops(dict(self.args, op="split"))
        project.verify_locks(self.root)
        project.undo(self.root)
        self.assertEqual(self.path.read_bytes(), self.before)
        self.assertEqual(set(self.path.parent.rglob("*")), {self.path, sibling})

    def test_abc(self):
        helper.cmd_abc_write(dict(self.args, abc="X:1\nM:4/4\nL:1/4\nK:C\nC D E F|\n"))
        project.undo(self.root)
        self.assertEqual(self.path.read_bytes(), self.before)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_existing_asset(self):
        orphan = self.path.with_name("b.mid")
        orphan.write_bytes(self.before)
        with self.assertRaises((FileExistsError, helper.BridgeError)):
            helper.cmd_track_add(dict(self.args, track="b"))
        self.assertEqual(orphan.read_bytes(), self.before)

    def test_shared_source(self):
        project.add_track(self.root, "protected", "midi", "midi/a.mid")
        project.lock_track(self.root, "protected")
        with self.assertRaises((PermissionError, helper.BridgeError)):
            helper.cmd_midi_ops(dict(self.args, op="transpose", args={"semitones": 1}))
        project.verify_locks(self.root)

    def test_split_rollback(self):
        with patch.object(project, "add_track", side_effect=ValueError("injected")):
            with self.assertRaisesRegex(ValueError, "injected"):
                helper.cmd_midi_ops(dict(self.args, op="split"))
        self.assertEqual(self.path.read_bytes(), self.before)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_import(self):
        take = self.root / "takes/first_take.wav"
        take.parent.mkdir(exist_ok=True)
        take.write_bytes(b"keep")
        with patch.object(ingest, "run_child") as run:
            for fn, args in [(ingest.import_audio, (take, "first take")), (ingest.record_mic, ("first take", 1, "mic"))]:
                with self.assertRaises(FileExistsError):
                    fn(self.root, *args)
            run.assert_not_called()

    def test_fx(self):
        gain = dict(fx="Gain", gain_db=0)
        drive = dict(fx="Distortion", drive_db=0)
        helper.cmd_track_fx(dict(self.args, fx=[drive, gain]))
        lane = dict(stage=1, param="gain_db", points=[[0, 0], [1, -8]])
        helper.cmd_track_automation(dict(self.args, automation={"fx": [lane]}))
        edited = helper.cmd_track_fx(dict(self.args, fx=[gain, drive]))["track"]
        self.assertEqual(edited["automation"]["fx"], [dict(lane, stage=0)])
        edited = helper.cmd_track_fx(dict(self.args, fx=[drive]))["track"]
        self.assertFalse(edited["automation"].get("fx"))
        project.undo(self.root)
        self.assertEqual(project.load_song(self.root)["tracks"]["a"]["automation"]["fx"][0]["stage"], 0)

    def test_duplicate_stage(self):
        stages = [{"fx": "Gain"}, {"fx": "Gain"}]
        helper.cmd_track_fx(dict(self.args, fx=stages))
        lane = dict(stage=1, param="gain_db", points=[[0, 0], [1, -8]])
        helper.cmd_track_automation(dict(self.args, automation={"fx": [lane]}))
        edited = helper.cmd_track_fx(dict(self.args, fx=stages, stageOrder=[1, 0]))["track"]
        self.assertEqual(edited["automation"]["fx"], [dict(lane, stage=0)])

    def test_mp3(self):
        helper.cmd_track_fx(dict(self.args, fx=[dict(fx="MP3Compressor")]))
        lane = dict(stage=0, param="vbr_quality", points=[[0, 3]])
        with self.assertRaises(helper.BridgeError):
            helper.cmd_track_automation(dict(self.args, automation={"fx": [lane]}))


if __name__ == "__main__":
    unittest.main()
