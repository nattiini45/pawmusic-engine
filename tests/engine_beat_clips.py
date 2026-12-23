"""Beat-locked and fixed-time audio clips through song tempo changes.

Drives the real project and DAW commands on rendered files: no mocks.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import mido
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import daw
import midi_ops
import project
import timing

S = daw.S
GRID_TOLERANCE = 48  # samples (1 ms at 48 kHz)


def cli(module, *argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert module.main([str(a) for a in argv]) == 0
    return json.loads(out.getvalue())


def impulse_take(path, bpm, beats, tail_s=1.0):
    beat = 60.0 / bpm
    x = np.zeros((int(beats * beat * S + tail_s * S), 2), np.float32)
    for b in range(beats):
        x[int(round(b * beat * S))] = 0.9
    sf.write(path, x, S, subtype="FLOAT")
    return x


def onsets(audio, threshold=0.3):
    return np.flatnonzero(np.abs(audio).max(axis=1) > threshold)


def f0(mono):
    seg = mono * np.hanning(len(mono))
    spec = np.abs(np.fft.rfft(seg, 8 * len(seg)))
    k = int(np.argmax(spec))
    a, b, c = np.log(spec[k - 1 : k + 2] + 1e-30)
    return (k + 0.5 * (a - c) / (a - 2 * b + c)) * S / (8 * len(seg))


class BeatClipTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.song = Path(tmp.name) / "Song"
        cli(project, "init", self.song, "--bpm", 100, "--bars", 8)
        song = project.load_song(self.song)
        song["master"]["ceiling_db"] = None
        project.save_song(self.song, song)
        self.take = impulse_take(self.song / "takes/drums.wav", 100, 32)

    def render(self, tag, **kw):
        kw.setdefault("final", True)
        receipt = daw.render_song(self.song, tag=tag, encode_flac=False, measure_loudness=False, **kw)
        stems = {p.stem: sf.read(p, always_2d=True, dtype="float32")[0]
                 for p in (self.song / "renders" / tag / "stems").glob("*.wav")}
        return receipt, stems

    def add_drums(self, *extra):
        return cli(project, "add-track", self.song, "--id", "drums", "--kind", "stem",
                   "--source", "takes/drums.wav", *extra)

    def test_beat_locked_take_follows_tempo_with_midi(self):
        track = self.add_drums("--timebase", "beats")
        self.assertEqual(track["source_bpm"], 100.0)
        mid = mido.MidiFile(ticks_per_beat=480)
        part = mido.MidiTrack()
        mid.tracks.append(part)
        for bar in range(8):
            part.append(mido.Message("note_on", note=40, velocity=100, time=0 if bar == 0 else 960))
            part.append(mido.Message("note_off", note=40, velocity=0, time=960))
        mid.save(self.song / "midi/bass.mid")
        cli(project, "add-track", self.song, "--id", "bass", "--kind", "midi", "--source", "midi/bass.mid")
        result = cli(project, "set-tempo", self.song, "--bpm", 120)
        self.assertEqual((result["previous_bpm"], result["bpm"]), (100.0, 120.0))
        self.assertEqual(result["beat_locked"], ["drums"])
        self.assertEqual(result["warnings"], [])
        receipt, stems = self.render("t120")
        self.assertEqual(receipt["truncated"], {})
        hits = onsets(stems["drums"])
        self.assertEqual(len(hits), 32)
        grid = np.round(np.arange(32) * 0.5 * S)
        self.assertLessEqual(np.abs(hits - grid).max(), GRID_TOLERANCE)
        bass = np.abs(stems["bass"]).max(axis=1)
        for bar in range(8):
            at = bar * 2 * S
            first = at + int(np.flatnonzero(bass[at : at + S // 4] > 1e-3)[0])
            self.assertLessEqual(abs(first - hits[bar * 4]), GRID_TOLERANCE)

    def test_clip_length_trim_and_fixed_time_override(self):
        self.add_drums("--timebase", "beats")
        clips = [
            {"start_bar": 1, "trim_start_s": 2.4, "trim_end_s": 4.8},
            {"start_bar": 4, "trim_start_s": 0.0, "trim_end_s": 2.4, "timebase": "seconds"},
        ]
        cli(project, "update-track", self.song, "--id", "drums", "--clips-json", json.dumps(clips))
        cli(project, "set-tempo", self.song, "--bpm", 120)
        _, stems = self.render("clips")
        hits = onsets(stems["drums"])
        # Beat-locked: 4 beats of the 100 bpm take become 4 beats at 120 from bar 1.
        np.testing.assert_allclose(hits[:4], np.round(2.0 * S + np.arange(4) * 0.5 * S), atol=GRID_TOLERANCE)
        # Fixed time: the second clip keeps 0.6 s spacing from bar 4.
        np.testing.assert_array_equal(hits[4:], np.round(8.0 * S + np.arange(4) * 0.6 * S).astype(int))
        song = project.load_song(self.song)
        audio = daw._load_audio_stereo_48k(self.song / "takes/drums.wav")
        timing_info = daw._clip_timing(song["tracks"]["drums"], 120.0)
        segment = daw._clip_segment(audio, clips[0], 2.0, timing_info)
        self.assertEqual(len(segment), round(2.4 * S * 100 / 120))

    def test_fixed_time_old_and_new_controls_and_truncation_refusal(self):
        self.add_drums()
        _, before = self.render("t100")
        cli(project, "update-track", self.song, "--id", "drums", "--timebase", "seconds")
        result = cli(project, "set-tempo", self.song, "--bpm", 120)
        self.assertEqual(result["fixed_time"], ["drums"])
        self.assertTrue(any("keeps its recorded speed" in w for w in result["warnings"]))
        self.assertTrue(any("past the song end" in w for w in result["warnings"]))
        with self.assertRaisesRegex(ValueError, "cut off audible material.*drums"):
            self.render("refused")
        self.assertFalse((self.song / "renders/refused").exists())
        preview, stems = self.render("preview", final=False)
        self.assertGreater(preview["truncated"]["drums"]["seconds_past_end"], 0)
        self.assertTrue(preview["warnings"])
        receipt, cut = self.render("accepted", allow_truncation=True)
        self.assertIn("drums", receipt["truncated"])
        # Old songs keep their sound: the fixed-time stem is the same take, cut at the new end.
        np.testing.assert_array_equal(cut["drums"], before["drums"][: len(cut["drums"])])
        song = project.load_song(self.song)
        song["tracks"]["drums"].pop("timebase")
        project.save_song(self.song, song)
        _, legacy = self.render("legacy", allow_truncation=True)
        np.testing.assert_array_equal(legacy["drums"], cut["drums"])

    def test_tempo_round_trip_is_bit_exact_and_undoable(self):
        self.add_drums()
        _, fixed = self.render("fixed")
        cli(project, "update-track", self.song, "--id", "drums", "--timebase", "beats")
        _, locked = self.render("locked")
        np.testing.assert_array_equal(locked["drums"], fixed["drums"])
        cli(project, "set-tempo", self.song, "--bpm", 120)
        cli(project, "set-tempo", self.song, "--bpm", 100)
        _, back = self.render("back")
        np.testing.assert_array_equal(back["drums"], fixed["drums"])
        cli(project, "set-tempo", self.song, "--bpm", 120)
        cli(project, "undo", self.song)
        self.assertEqual(project.load_song(self.song)["bpm"], 100.0)
        for _ in range(2):
            cli(project, "undo", self.song)
        self.assertEqual(project.load_song(self.song)["tracks"]["drums"]["timebase"], "beats")
        cli(project, "undo", self.song)
        self.assertNotIn("timebase", project.load_song(self.song)["tracks"]["drums"])

    def test_sustained_pitch_is_kept(self):
        t = np.arange(4 * S) / S
        tone = 0.5 * np.sign(np.sin(2 * np.pi * 220.0 * t)) * np.exp(-t / 8)
        sf.write(self.song / "takes/drums.wav", np.stack([tone, tone], 1).astype(np.float32), S, subtype="FLOAT")
        self.add_drums("--timebase", "beats")
        song = project.load_song(self.song)
        song["bars"] = 2
        project.save_song(self.song, song)
        for bpm in (120, 80):
            cli(project, "set-tempo", self.song, "--bpm", bpm)
            _, stems = self.render(f"tone{bpm}", allow_truncation=True)
            length = round(4 * S * 100 / bpm)
            voiced = np.flatnonzero(np.abs(stems["drums"][:, 0]) > 1e-4)
            self.assertLessEqual(abs(voiced[-1] + 1 - length), 2)
            mono = stems["drums"][S // 2 : S // 2 + S, 0].astype(np.float64)
            self.assertLess(abs(1200 * np.log2(f0(mono) / 220.0)), 5.0, bpm)

    def test_partial_print_cache_and_invalidation(self):
        self.add_drums("--timebase", "beats")
        cli(project, "set-tempo", self.song, "--bpm", 120)
        first, full = self.render("full")
        self.assertEqual(first["rendered_tracks"], ["drums"])
        again, _ = self.render("again")
        self.assertEqual(again["cached_tracks"], ["drums"])
        part = daw.render_song(self.song, tag="part", encode_flac=False, measure_loudness=False,
                               start_bar=2, end_bar=5)
        self.assertNotIn("drums", part["truncated"])
        piece = sf.read(self.song / "renders/part/stems/drums.wav", always_2d=True, dtype="float32")[0]
        np.testing.assert_array_equal(piece, full["drums"][4 * S : 10 * S])
        cli(project, "update-track", self.song, "--id", "drums", "--warp-mode", "slices")
        sliced, stems = self.render("slices")
        self.assertEqual(sliced["rendered_tracks"], ["drums"])
        self.assertEqual(len(onsets(stems["drums"])), 32)

    def test_silence_and_loop_edges(self):
        sf.write(self.song / "takes/drums.wav", np.zeros((5 * S, 2), np.float32), S, subtype="FLOAT")
        self.add_drums("--timebase", "beats")
        cli(project, "set-tempo", self.song, "--bpm", 133)
        receipt, stems = self.render("silent")
        self.assertFalse(np.any(stems["drums"]))
        self.assertEqual(receipt["truncated"], {})
        impulse_take(self.song / "takes/drums.wav", 100, 32)
        song = project.load_song(self.song)
        song["loop"] = {"enabled": True, "start_bar": 0, "end_bar": 4, "tail_wrap_s": 0.5}
        song["bpm"] = 120.0
        song["tracks"]["drums"]["clips"] = [{"start_bar": 0, "trim_end_s": 16 * 0.6}]
        project.save_song(self.song, song)
        receipt, stems = self.render("loop")
        self.assertEqual(len(stems["drums"]), 8 * S)
        np.testing.assert_allclose(onsets(stems["drums"]), np.round(np.arange(16) * 0.5 * S), atol=GRID_TOLERANCE)

    def short_song(self, bpm):
        song = project.load_song(self.song)
        song.update(bpm=float(bpm), bars=1)
        song["master"]["tail_pad_s"] = 0.0
        project.save_song(self.song, song)

    def test_truncation_measures_the_played_tail(self):
        t = np.arange(2 * S) / S
        tone = 0.5 * np.sin(2 * np.pi * 220.0 * t)
        sf.write(self.song / "takes/drums.wav", np.stack([tone, tone], 1).astype(np.float32), S, subtype="FLOAT")
        self.short_song(80)
        self.add_drums("--timebase", "beats", "--source-bpm", 160, "--warp-mode", "slices")
        receipt, _ = self.render("padded")
        self.assertEqual(receipt["warnings"], [])
        cli(project, "update-track", self.song, "--id", "drums", "--warp-mode", "stretch")
        with self.assertRaisesRegex(ValueError, "drums"):
            self.render("stretched")

    def test_truncation_threshold_includes_track_gain(self):
        tail = np.zeros((4 * S, 2), np.float32)
        tail[3 * S :] = 10 ** (-65 / 20)
        sf.write(self.song / "takes/drums.wav", tail, S, subtype="FLOAT")
        self.short_song(120)
        self.add_drums("--gain-db", 12)
        with self.assertRaisesRegex(ValueError, "drums"):
            self.render("boosted")
        tail[3 * S :] = 10 ** (-10 / 20)
        sf.write(self.song / "takes/drums.wav", tail, S, subtype="FLOAT")
        cli(project, "update-track", self.song, "--id", "drums", "--gain-db", -60)
        receipt, _ = self.render("faded")
        self.assertEqual(receipt["warnings"], [])
        self.assertIn("drums", receipt["truncated"])

    def cut_take(self, seconds, level=0.5, channels=(1, 1), rate=S):
        """A take whose second half lands past the end of a one-bar, two-second song."""
        take = np.zeros((int(seconds * rate), 2), np.float32)
        take[int(2 * rate) :] = np.asarray(channels, np.float32) * level
        take[: int(rate)] = 0.5
        sf.write(self.song / "takes/drums.wav", take, rate, subtype="FLOAT")
        self.short_song(120)

    def test_naming_the_whole_song_as_a_range_keeps_the_cut_check(self):
        self.cut_take(4)
        self.add_drums()
        for window in ({"start_bar": 0}, {"end_bar": 1}, {"preroll_s": 0.5}):
            with self.subTest(**window), self.assertRaisesRegex(ValueError, "drums"):
                self.render("whole", **window)

    def test_tails_that_add_up_past_the_threshold_are_refused(self):
        self.cut_take(4, level=10 ** (-64 / 20))
        self.add_drums()
        self.assertEqual(self.render("one")[0]["warnings"], [])
        cli(project, "update-track", self.song, "--id", "drums",
            "--clips-json", json.dumps([{"start_bar": 0}, {"start_bar": 0}]))
        with self.assertRaisesRegex(ValueError, "drums"):
            self.render("two")

    def test_a_cut_that_pan_and_automation_silence_is_not_refused(self):
        self.cut_take(4, channels=(1, 0))
        self.add_drums("--pan", 1)
        self.assertEqual(self.render("panned away")[0]["warnings"], [])
        self.cut_take(3, level=10 ** (-80 / 20))
        cli(project, "update-track", self.song, "--id", "drums", "--pan", 0)
        song = project.load_song(self.song)
        song["tracks"]["drums"]["automation"] = {"gain_db": [[0, 0], [1.5, 0], [10, 60]]}
        project.save_song(self.song, song)
        self.assertEqual(self.render("raised later")[0]["warnings"], [])
        song["tracks"]["drums"]["automation"] = {"gain_db": [[1, 0], [1.5, 60]]}
        project.save_song(self.song, song)
        with self.assertRaisesRegex(ValueError, "drums"):
            self.render("raised inside the cut")

    def test_export_refuses_a_preview_that_cut_the_song(self):
        self.cut_take(4)
        self.add_drums()
        self.render("latest", final=False)
        for command in ("export-mmp", "export-dawproject"):
            with self.subTest(command), self.assertRaisesRegex(ValueError, "cut off"):
                daw.main([command, str(self.song), str(self.song.parent / command)])
        self.render("latest", final=False, allow_truncation=True)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(daw.main(["export-dawproject", str(self.song), str(self.song.parent / "ok.dawproject")]), 0)

    def test_no_cache_converts_the_source_again(self):
        self.cut_take(2, rate=44100)
        self.add_drums()
        self.render("first")
        entry = next((self.song / ".paw_cache").glob("source48_*.wav"))
        sf.write(entry, np.zeros_like(sf.read(entry, dtype="float32")[0]), S, subtype="FLOAT")
        _, stems = self.render("fresh", use_cache=False)
        self.assertGreater(np.abs(stems["drums"]).max(), 0.3)

    def add_late_note(self, *extra):
        notes = [midi_ops.Note(0, 1, 60, 90), midi_ops.Note(8, 1, 64, 90)]
        midi_ops.write_midi(midi_ops.MidiDocument(480, 120, (4, 4), notes, []), self.song / "midi/late.mid")
        cli(project, "add-track", self.song, "--id", "late", "--kind", "midi", "--source", "midi/late.mid", *extra)

    def test_guitar_notes_past_the_end_are_refused(self):
        self.short_song(120)
        job = {"notes": [[0.2, 72, 0.5, 100, 40, 0], [12.0, 74, 1.0, 100, 40, 0]]}
        (self.song / "midi/lead.json").write_text(json.dumps(job), encoding="utf-8")
        project.add_track(self.song, "lead", "midi", "midi/lead.json", engine={"type": "guitar"})
        with self.assertRaisesRegex(ValueError, "'lead' has 1 note"):
            self.render("guitar")
        self.assertEqual(daw._content_past_end(self.song, project.load_song(self.song)["tracks"], 120, 2.0, 15 * S), {})

    def test_notes_that_the_track_gain_silences_are_not_refused(self):
        self.short_song(120)
        self.add_late_note("--gain-db", -90)
        self.assertEqual(self.render("silent")[0]["warnings"], [])
        cli(project, "update-track", self.song, "--id", "late", "--gain-db", -12)
        with self.assertRaisesRegex(ValueError, "late"):
            self.render("audible")

    def test_effects_that_lift_a_cut_keep_it_refused(self):
        self.short_song(120)
        boost = [{"fx": "Gain", "gain_db": 40}]
        self.add_late_note("--gain-db", -80)
        song = project.load_song(self.song)
        song["tracks"]["late"]["fx"] = boost
        project.save_song(self.song, song)
        with self.assertRaisesRegex(ValueError, "late"):
            self.render("lifted note")
        cli(project, "remove-track", self.song, "--id", "late")
        self.cut_take(4, level=10 ** (-70 / 20))
        self.add_drums()
        self.assertEqual(self.render("quiet")[0]["warnings"], [])
        song = project.load_song(self.song)
        song["tracks"]["drums"]["fx"] = boost
        project.save_song(self.song, song)
        with self.assertRaisesRegex(ValueError, "drums"):
            self.render("lifted audio")

    def test_a_send_that_lifts_a_cut_keeps_it_refused(self):
        self.cut_take(4, level=10 ** (-20 / 20))
        self.add_drums("--gain-db", -60)
        song = project.load_song(self.song)
        song["tracks"]["drums"]["sends"] = {"room": 0.0}
        project.save_song(self.song, song)
        self.assertEqual(self.render("quiet send")[0]["warnings"], [])
        song["returns"]["room"] = {"chain": [{"fx": "Gain", "gain_db": 40}], "gain_db": 0.0}
        project.save_song(self.song, song)
        with self.assertRaisesRegex(ValueError, "drums"):
            self.render("lifted send")
        song["tracks"]["drums"].update(sends={}, automation={"sends": {"room": [[0, 0.0]]}})
        project.save_song(self.song, song)
        with self.assertRaisesRegex(ValueError, "drums"):
            self.render("automated send")

    def test_a_cut_is_measured_with_its_returns_added(self):
        self.cut_take(4, level=10 ** (-63 / 20))
        self.add_drums()
        self.assertEqual(self.render("dry")[0]["warnings"], [])
        song = project.load_song(self.song)
        song["tracks"]["drums"]["sends"] = {"room": 0.0}
        song["returns"]["room"] = {"chain": [{"fx": "Gain", "gain_db": 0}], "gain_db": 0.0}
        project.save_song(self.song, song)
        with self.assertRaisesRegex(ValueError, "drums"):
            self.render("with send")

    def earlier_receipt(self, **window):
        self.render("latest", final=False, **window)
        path = self.song / "renders/latest/render_receipt.json"
        receipt = json.loads(path.read_text(encoding="utf-8"))
        del receipt["truncation_accepted"]
        path.write_text(json.dumps(receipt), encoding="utf-8")

    def test_export_checks_a_render_made_before_the_song_end_check(self):
        self.cut_take(4)
        self.add_drums()
        self.earlier_receipt()
        for export in (daw.export_mmp, daw.export_dawproject):
            with self.subTest(export.__name__), self.assertRaisesRegex(ValueError, "--tag latest --allow-truncation"):
                export(self.song, self.song.parent / export.__name__)
        self.earlier_receipt(start_bar=0.5)
        daw.export_dawproject(self.song, self.song.parent / "range.dawproject")
        self.cut_take(2)
        self.earlier_receipt()
        daw.export_dawproject(self.song, self.song.parent / "whole.dawproject")

    def test_set_tempo_reads_the_timebase_the_clips_use(self):
        self.add_drums("--source-bpm", 100)
        cli(project, "update-track", self.song, "--id", "drums",
            "--clips-json", json.dumps([{"start_bar": 0, "timebase": "beats"}]))
        result = cli(project, "set-tempo", self.song, "--bpm", 120)
        self.assertEqual((result["beat_locked"], result["fixed_time"], result["warnings"]), (["drums"], [], []))

    def test_set_tempo_warns_only_about_tracks_that_play(self):
        self.short_song(120)
        self.add_late_note()
        sf.write(self.song / "takes/drums.wav", np.zeros((S, 2), np.float32), S, subtype="FLOAT")
        self.add_drums()
        cli(project, "update-track", self.song, "--id", "drums", "--solo", "true")
        warnings = cli(project, "set-tempo", self.song, "--bpm", 100)["warnings"]
        self.assertFalse([w for w in warnings if "late" in w], warnings)

    def test_truncation_counts_held_and_placed_notes(self):
        self.short_song(120)
        mid = mido.MidiFile(ticks_per_beat=480)
        part = mido.MidiTrack()
        mid.tracks.append(part)
        part.append(mido.Message("note_on", note=60, velocity=100, time=3 * 480))
        part.append(mido.Message("note_off", note=60, velocity=0, time=2 * 480))
        mid.save(self.song / "midi/held.mid")
        cli(project, "add-track", self.song, "--id", "held", "--kind", "midi", "--source", "midi/held.mid")
        with self.assertRaisesRegex(ValueError, "held.*sounding past"):
            self.render("held")
        mid.tracks[0][:] = [mido.Message("note_on", note=60, velocity=100, time=2 * 480),
                            mido.Message("note_off", note=60, velocity=0, time=480)]
        mid.save(self.song / "midi/held.mid")
        self.assertEqual(self.render("inside")[0]["truncated"], {})
        clips = [{"start_bar": 0.5, "trim_start_s": 0.0, "trim_end_s": 2.0}]
        cli(project, "update-track", self.song, "--id", "held", "--clips-json", json.dumps(clips))
        with self.assertRaisesRegex(ValueError, "held"):
            self.render("placed")
        cli(project, "update-track", self.song, "--id", "held", "--clips-json", "null")
        song = project.load_song(self.song)
        song.update(bpm=137.0, bars=4)
        project.save_song(self.song, song)
        mid.tracks[0][:] = [mido.Message("note_on", note=60, velocity=100, time=15 * 480),
                            mido.Message("note_off", note=60, velocity=0, time=480)]
        mid.save(self.song / "midi/held.mid")
        self.assertEqual(self.render("at_end")[0]["truncated"], {})

    def test_invalid_timing_is_refused(self):
        (self.song / "midi/a.mid").write_bytes(b"")
        mid = mido.MidiFile()
        mid.tracks.append(mido.MidiTrack())
        mid.save(self.song / "midi/a.mid")
        for argv, message in [
            (("--id", "m", "--kind", "midi", "--source", "midi/a.mid", "--timebase", "beats"), "only audio"),
            (("--id", "d", "--kind", "stem", "--source", "takes/drums.wav", "--source-bpm", "0"), "source_bpm"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                cli(project, "add-track", self.song, *argv)
        with self.assertRaisesRegex(ValueError, "bpm"):
            cli(project, "set-tempo", self.song, "--bpm", "nan")
        self.assertEqual(project.load_song(self.song)["tracks"], {})


class TempoMapTests(unittest.TestCase):
    def test_steps_convert_both_ways(self):
        tempo = timing.TempoMap([(0, 100), (16, 120), (24, 60)])
        self.assertEqual(tempo.seconds_at(16), 9.6)
        self.assertAlmostEqual(tempo.seconds_at(24), 9.6 + 4.0)
        self.assertAlmostEqual(tempo.seconds_at(26), 13.6 + 2.0)
        for beat in (0.0, 3.5, 16.0, 20.25, 30.0):
            self.assertAlmostEqual(tempo.beat_at(tempo.seconds_at(beat)), beat)
        constant = timing.TempoMap.constant(120)
        self.assertEqual(constant.seconds_at(7.0), 7.0 * 60.0 / 120.0)
        for steps in ([(1, 120)], [(0, 120), (0, 100)], [(0, 0)]):
            with self.assertRaises(ValueError):
                timing.TempoMap(steps)

    def test_warp_across_a_tempo_step_lands_every_hit(self):
        take = np.zeros((int(32 * 0.6 * S) + S, 2), np.float32)
        for b in range(32):
            take[int(round(b * 0.6 * S))] = 0.9
        tempo = timing.TempoMap([(0, 100), (16, 120)])
        src, dst = timing.beat_locked_anchors(tempo, 0.0, len(take), 100, S)
        out = timing.warp(take, src, dst, S)
        expected = np.round([tempo.seconds_at(b) * S for b in range(32)])
        np.testing.assert_allclose(onsets(out), expected, atol=GRID_TOLERANCE)

    def test_a_compressed_short_slice_still_ends_on_its_tail(self):
        seg = np.stack([np.linspace(-0.5, 0.9, 9600)] * 2, axis=1)
        for length in (timing.FRAME, timing.FRAME + 1, 2400, timing.FRAME + 960, 4000):
            with self.subTest(length=length):
                out = timing._wsola(seg, length, S)
                self.assertEqual(len(out), length)
                np.testing.assert_allclose(out[0], seg[0], atol=1e-9)
                np.testing.assert_allclose(out[-1], seg[-1], atol=1e-9)

    def test_an_opposite_polarity_hit_moves_with_the_tempo(self):
        take = np.zeros((S, 2), np.float32)
        take[36000:36400] = (0.8, -0.8)
        self.assertEqual(len(timing.transients(take, S)), 1)
        out = timing.warp(take, [0, len(take)], [0, len(take) // 2], S, "slices")
        np.testing.assert_allclose(onsets(out)[:1], [18000], atol=GRID_TOLERANCE)

    def test_one_cancelled_hit_is_found_among_centred_ones(self):
        take = np.zeros((2 * S, 2), np.float32)
        for start, right in ((12000, 0.8), (36000, -0.8), (60000, 0.8)):
            take[start:start + 400] = (0.8, right)
        found = timing.transients(take, S)
        np.testing.assert_allclose(found, [12000, 36000, 60000], atol=GRID_TOLERANCE)

    def test_stretching_an_inverted_pair_matches_the_centred_one(self):
        tone = (0.4 * np.sin(2 * np.pi * 220 * np.arange(2 * S) / S)).astype(np.float32)
        anchors = [0, len(tone)], [0, len(tone) * 5 // 4]
        centred = timing.warp(np.stack([tone, tone], axis=1), *anchors, S)
        inverted = timing.warp(np.stack([tone, -tone], axis=1), *anchors, S)
        np.testing.assert_array_equal(inverted[:, 0], centred[:, 0])
        np.testing.assert_array_equal(inverted[:, 1], -centred[:, 0])


if __name__ == "__main__":
    unittest.main()
