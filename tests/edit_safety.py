"""Regression coverage for MIDI assets, session edits and automation."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import mido
import numpy as np
import soundfile as sf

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
        source = self.root / "source.wav"
        sf.write(source, np.full(480, 0.25, np.float32), 48000, subtype="FLOAT")

        def microphone(command, **_kw):
            sf.write(command[-1], np.full(480, 0.5, np.float32), 48000, subtype="FLOAT")
            return Mock(returncode=0)

        with patch.object(ingest, "run_child", side_effect=microphone):
            made = [ingest.import_audio(self.root, source, "first take"),
                    ingest.record_mic(self.root, "first take", 1, "mic")]
        self.assertEqual(take.read_bytes(), b"keep")
        self.assertEqual({Path(row["file"]).parent.name for row in made}, {"recordings"})
        self.assertEqual(len({row["file"] for row in made}), 2)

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

    def test_other_buffering_effects_take_no_automation(self):
        for name, param in (("GSMFullRateCompressor", "quality"), ("PitchShift", "semitones")):
            with self.subTest(effect=name):
                helper.cmd_track_fx(dict(self.args, fx=[dict(fx=name)]))
                lane = dict(stage=0, param=param, points=[[0, 8000]])
                with self.assertRaisesRegex(helper.BridgeError, f"{name} does not support parameter automation"):
                    helper.cmd_track_automation(dict(self.args, automation={"fx": [lane]}))

    def test_resample_takes_automation_as_before(self):
        helper.cmd_track_fx(dict(self.args, fx=[dict(fx="Resample")]))
        lane = dict(stage=0, param="target_sample_rate", points=[[0, 8000]])
        helper.cmd_track_automation(dict(self.args, automation={"fx": [lane]}))
        self.assertEqual(project.load_song(self.root)["tracks"]["a"]["automation"]["fx"],
                         [dict(lane, points=[[0.0, 8000.0]])])

    def test_fx_schema_says_which_settings_a_lane_can_move(self):
        movable = {(entry["fx"], p["name"]) for entry in helper.cmd_fx_schema(dict(engine=str(ROOT)))["schema"]
                   for p in entry["params"] if p["automatable"]}
        effects = {fx for fx, _param in movable}
        self.assertFalse(effects & {"MP3Compressor", "PitchShift", "GSMFullRateCompressor"})
        self.assertIn(("BrickwallLimiter", "ceiling_db"), movable)
        self.assertIn(("Resample", "target_sample_rate"), movable)
        for fixed in (("BrickwallLimiter", "lookahead_ms"), ("BrickwallLimiter", "true_peak"),
                      ("Resample", "quality"), ("LadderFilter", "mode")):
            self.assertNotIn(fixed, movable)

    def test_every_lane_studio_saves_renders(self):
        import daw
        import numpy as np

        audio = (np.random.default_rng(2).standard_normal((24000, 2)) * 0.1).astype(np.float32)
        refused = set()
        for entry in helper.cmd_fx_schema(dict(engine=str(ROOT)))["schema"]:
            for p in entry["params"]:
                if not p["automatable"]:
                    continue
                helper.cmd_track_fx(dict(self.args, fx=[dict(fx=entry["fx"])]))
                for points in ([[0, p["min"]], [0.2, p["max"]]], [[0, p["max"]], [0.2, p["min"]]]):
                    lane = dict(stage=0, param=p["name"], points=points)
                    try:
                        helper.cmd_track_automation(dict(self.args, automation={"fx": [lane]}))
                    except helper.BridgeError:
                        refused.add((entry["fx"], p["name"]))
                        continue
                    with self.subTest(effect=entry["fx"], param=p["name"], points=points):
                        track = project.load_song(self.root)["tracks"]["a"]
                        out = daw._apply_fx(audio, track["fx"], track["automation"]["fx"], bar_s=2.0)
                        self.assertEqual(out.shape, audio.shape)
                        self.assertTrue(np.isfinite(out).all())
        # The engine takes no release of 0 ms here, so the lane is turned down at the save.
        self.assertEqual(refused, {("BrickwallLimiter", "release_ms")})

    def test_a_lane_that_could_not_render_is_not_saved(self):
        for fx, param, points, message in (
                ("BrickwallLimiter", "lookahead_ms", [[0, 2], [1, 10]], "lookahead_ms cannot change"),
                ("Reverb", "room_size", [[0, 0.5], [1, 1.5]], "Room Size value must be between"),
                ("Gain", "gain", [[0, 0]], "Gain has no setting 'gain'"),
                ("Resample", "quality", [[0, 1]], "quality cannot be changed")):
            with self.subTest(effect=fx, param=param):
                helper.cmd_track_fx(dict(self.args, fx=[dict(fx=fx)]))
                lane = dict(stage=0, param=param, points=points)
                with self.assertRaisesRegex(helper.BridgeError, message):
                    helper.cmd_track_automation(dict(self.args, automation={"fx": [lane]}))

    def test_a_held_lookahead_lane_is_still_saved(self):
        helper.cmd_track_fx(dict(self.args, fx=[dict(fx="BrickwallLimiter")]))
        lane = dict(stage=0, param="lookahead_ms", points=[[0, 2], [1, 2]])
        helper.cmd_track_automation(dict(self.args, automation={"fx": [lane]}))
        self.assertEqual(len(project.load_song(self.root)["tracks"]["a"]["automation"]["fx"]), 1)

    def test_fx_schema_offers_only_the_mode_or_quality_a_song_can_name(self):
        schema = {entry["fx"]: {p["name"]: p for p in entry["params"]}
                  for entry in helper.cmd_fx_schema(dict(engine=str(ROOT)))["schema"]}
        for name, param, value in (("Resample", "quality", "WindowedSinc32"),
                                   ("GSMFullRateCompressor", "quality", "WindowedSinc8"),
                                   ("LadderFilter", "mode", "LPF12")):
            with self.subTest(effect=name):
                self.assertEqual((schema[name][param]["default"], schema[name][param]["options"]), (value, [value]))


if __name__ == "__main__":
    unittest.main()
