"""Regression tests for the surgical MIDI and ABC tools in Tools/midi_ops.py."""
import contextlib
import dataclasses
import io
import itertools
import os
import random
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import mido

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
import midi_ops as midi


def doc(notes, controls=(), bpm=120.0, tpb=480, ts=(4, 4)):
    return midi.MidiDocument(tpb, bpm, ts, list(notes), list(controls))


class SliceKeepsPatch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_slice_carries_patch_selection(self):
        src = self.root / "src.mid"
        midi.write_midi(doc([midi.Note(16, 1, 60, 90, 0, 0)],
                            [midi.ControlEvent(0.0, "program_change", 0, 0, program=24)]), src)
        out = self.root / "slice.mid"
        midi.slice_midi(src, out, 4, 8)
        got = midi.read_midi(out)
        self.assertEqual([(c.kind, c.beat, c.program) for c in got.controls],
                         [("program_change", 0.0, 24)])
        self.assertEqual([(n.start_beat, n.pitch) for n in got.notes], [(0.0, 60)])

    def test_rearrange_brings_no_patch_from_outside_a_section(self):
        src = self.root / "src.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0), midi.Note(4, 1, 62, 90, 0, 0)],
                            [midi.ControlEvent(0.0, "program_change", 0, 0, program=24),
                             midi.ControlEvent(4.0, "program_change", 0, 0, program=5)]), src)
        out = self.root / "rearr.mid"
        midi.rearrange_midi(src, out, {"A": (0.0, 1.0), "B": (1.0, 2.0)}, ["B", "A"])
        got = midi.read_midi(out)
        # Section B starts at beat 4: it inherits program 24 from before the cut and
        # then selects program 5 at its own first beat; section A follows at beat 4.
        self.assertEqual([(c.beat, c.program) for c in got.controls],
                         [(0.0, 5), (4.0, 24)])
        self.assertEqual([(n.start_beat, n.pitch) for n in got.notes], [(0.0, 62), (4.0, 60)])


class TempoMapSurvives(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def two_tempo_file(self):
        """Four beats at 120 bpm, then four beats at 60 bpm: 6.0 s in total."""
        mid = mido.MidiFile(type=1, ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
        tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        tr.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
        tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480 * 4))
        tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(60), time=0))
        tr.append(mido.Message("note_on", channel=0, note=62, velocity=90, time=0))
        tr.append(mido.Message("note_off", channel=0, note=62, velocity=0, time=480 * 4))
        tr.append(mido.MetaMessage("end_of_track", time=0))
        src = self.root / "tempo.mid"
        mid.save(str(src))
        return src

    def test_quantize_keeps_tempo_map(self):
        src = self.two_tempo_file()
        out = self.root / "q.mid"
        midi.quantize_midi(src, out, grid=0.25, strength=1.0)
        after = mido.MidiFile(str(out))
        self.assertEqual(sum(1 for m in after if m.type == "set_tempo"), 2)
        self.assertAlmostEqual(after.length, mido.MidiFile(str(src)).length, places=3)

    def test_slice_keeps_tempo_map(self):
        src = self.two_tempo_file()
        out = self.root / "slice.mid"
        midi.slice_midi(src, out, 1, 2)
        after = mido.MidiFile(str(out))
        self.assertEqual([m.tempo for m in after if m.type == "set_tempo"], [mido.bpm2tempo(60)])
        self.assertAlmostEqual(after.length, 4.0, places=3)

    def test_json_round_trip_keeps_tempo_map(self):
        src = self.two_tempo_file()
        copy = self.root / "copy.mid"
        midi.from_json(midi.to_json_dict(src), copy)
        after = mido.MidiFile(str(copy))
        self.assertEqual(sum(1 for m in after if m.type == "set_tempo"), 2)
        self.assertAlmostEqual(after.length, mido.MidiFile(str(src)).length, places=3)

    def test_json_round_trip_keeps_every_tempo_exact(self):
        src = raw_file(self.root / "slow.mid", [(0, mido.MetaMessage("set_tempo", tempo=6000001)), (0, ON),
                                                (4, mido.MetaMessage("set_tempo", tempo=16777213)), (8, OFF)])
        copy = self.root / "copy.mid"
        midi.from_json(midi.to_json_dict(src), copy)
        self.assertEqual([m.tempo for m in mido.merge_tracks(mido.MidiFile(str(copy)).tracks)
                          if m.type == "set_tempo"], [6000001, 16777213])


def tempos(path):
    out = []
    for track in mido.MidiFile(str(path)).tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                out.append((tick, round(mido.tempo2bpm(msg.tempo), 2)))
    return out


def raw_file(path, events, tpb=480):
    """Write events as [(beat, message)] in the given order, so same-tick order is kept."""
    mid = mido.MidiFile(ticks_per_beat=tpb)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    last = 0
    for beat, message in events:
        tick = int(beat * tpb)
        track.append(message.copy(time=tick - last))
        last = tick
    mid.save(str(path))
    return path


def set_tempo(bpm):
    return mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))


def meter(numerator):
    return mido.MetaMessage("time_signature", numerator=numerator, denominator=4)


ON = mido.Message("note_on", note=60, velocity=90)
OFF = mido.Message("note_off", note=60)


class TempoOverridesAndDelayedChanges(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def steady(self):
        return raw_file(self.root / "steady.mid", [(0, set_tempo(120)), (0, ON), (4, OFF)])

    def delayed(self):
        """Four beats at MIDI's default 120, then four at 60."""
        return raw_file(self.root / "delayed.mid",
                        [(0, ON), (4, OFF), (4, set_tempo(60)), (4, ON), (8, OFF)])

    def test_merge_bpm_replaces_the_stored_tempo(self):
        out = self.root / "merged.mid"
        midi.merge_midis([self.steady()], out, bpm=90)
        self.assertEqual(tempos(out), [(0, 90.0)])
        midi.merge_midis([self.delayed()], out)
        self.assertEqual(tempos(out), [(1920, 60.0)])

    def test_from_json_bpm_replaces_an_exported_tempo_map(self):
        out = self.root / "json.mid"
        payload = midi.to_json_dict(self.steady())
        midi.from_json(payload, out, bpm=90)
        self.assertEqual(tempos(out), [(0, 90.0)])
        midi.from_json(payload, out)
        self.assertEqual(tempos(out), [(0, 120.0)])

    def test_a_later_first_change_keeps_the_default_start_tempo(self):
        src = self.delayed()
        self.assertEqual(midi.read_midi(src).bpm, 120.0)
        out = self.root / "slice.mid"
        midi.slice_midi(src, out, 0, 1)
        self.assertEqual(tempos(out), [(0, 120.0)])
        self.assertAlmostEqual(mido.MidiFile(str(out)).length, 2.0, places=3)
        midi.rearrange_midi(src, out, {"slow": (1, 2), "fast": (0, 1)}, ["slow", "fast"])
        self.assertEqual(tempos(out), [(0, 60.0), (1920, 120.0)])

    def test_json_bpm_holds_until_a_later_first_change(self):
        out = self.root / "json.mid"
        midi.from_json({"bpm": 90, "tempo_map": [[4, 60]],
                        "notes": [{"beat": 0, "dur": 4, "pitch": 60}, {"beat": 4, "dur": 4, "pitch": 62}]}, out)
        self.assertEqual(tempos(out), [(0, 90.0), (3840, 60.0)])
        self.assertAlmostEqual(mido.MidiFile(str(out)).length, 4 * 60 / 90 + 4.0, places=3)

    def test_same_tick_changes_keep_their_order(self):
        src = raw_file(self.root / "same.mid",
                       [(0, set_tempo(100)), (0, set_tempo(120)), (0, ON), (12, OFF)])
        self.assertEqual(midi.read_midi(src).bpm, 120.0)
        out = self.root / "slice.mid"
        midi.slice_midi(src, out, 1, 2)
        self.assertEqual(tempos(out), [(0, 120.0)])


class SliceBankOrder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def sliced(self, *controls):
        src, out = self.root / "src.mid", self.root / "out.mid"
        midi.write_midi(doc([midi.Note(16, 1, 60, 90, 0, 0)], controls), src)
        midi.slice_midi(src, out, 4, 8)
        return [("program", c.program) if c.kind == "program_change" else (c.control, c.value)
                for c in midi.read_midi(out).controls]

    @staticmethod
    def program(beat, number):
        return midi.ControlEvent(beat, "program_change", 0, 0, program=number)

    @staticmethod
    def cc(beat, control, value):
        return midi.ControlEvent(beat, "control_change", 0, 0, control=control, value=value)

    def test_a_bank_chosen_before_the_program_stays_before_it(self):
        self.assertEqual(self.sliced(self.program(0, 1), self.cc(1, 0, 2), self.program(2, 5)),
                         [(0, 2), ("program", 5)])

    def test_a_bank_chosen_after_the_program_stays_pending(self):
        self.assertEqual(self.sliced(self.cc(0, 0, 2), self.program(1, 5), self.cc(2, 0, 3)),
                         [(0, 2), ("program", 5), (0, 3)])

    def test_both_bank_bytes_keep_their_order(self):
        self.assertEqual(self.sliced(self.cc(0, 32, 1), self.cc(0.5, 0, 2), self.program(1, 5)),
                         [(32, 1), (0, 2), ("program", 5)])


class SliceParameterOrder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def sliced(self, before, inside=()):
        controls = [midi.ControlEvent(beat, "control_change", 0, 0, control=c, value=v)
                    for beat, pairs in ((0.0, before), (5.0, inside)) for c, v in pairs]
        midi.write_midi(doc([midi.Note(4, 1, 60, 90, 0, 0)], controls), self.root / "src.mid")
        midi.slice_midi(self.root / "src.mid", self.root / "out.mid", 1, 2)
        return [(c.control, c.value) for c in midi.read_midi(self.root / "out.mid").controls]

    def test_a_deselected_parameter_is_still_set_first(self):
        bend = [(101, 0), (100, 0), (6, 12), (101, 127), (100, 127)]
        self.assertEqual(self.sliced(bend), bend)
        self.assertEqual(self.sliced([*bend, (6, 40)]), bend, "data entry with nothing selected changes nothing")

    def test_each_parameter_keeps_its_own_value(self):
        got = self.sliced([(101, 0), (100, 0), (6, 2), (6, 12), (38, 5), (101, 0), (100, 1), (6, 70),
                           (99, 3), (98, 4), (6, 9)])
        self.assertEqual(got, [(101, 0), (100, 0), (6, 12), (38, 5), (101, 0), (100, 1), (6, 70),
                               (99, 3), (98, 4), (6, 9)])

    def rearranged(self, controls, order, sections=None):
        events = [midi.ControlEvent(beat, "control_change", 0, 0, control=c, value=v) for beat, c, v in controls]
        midi.write_midi(doc([midi.Note(b, 1, 60, 90, 0, 0) for b in range(12)], events), self.root / "src.mid")
        midi.rearrange_midi(self.root / "src.mid", self.root / "out.mid",
                            sections or {"A": (0, 1), "B": (1, 2), "C": (2, 3)}, order)
        return [(round(c.beat), c.control, c.value) for c in midi.read_midi(self.root / "out.mid").controls]

    def test_a_setting_stepped_with_no_coarse_value_is_left_as_it_was(self):
        select = [(0, 101, 0), (0, 100, 0)]
        for controls, order in (
            ([(1, 96, 0), (5, 96, 0)], "AC"),
            ([(0, 38, 3), (5, 96, 0), (6, 38, 9)], "AC"),
            ([(0, 38, 127), (1, 96, 0), (5, 96, 0)], "BB"),
            ([(1, 96, 0), (5, 96, 0)], "AAC"),
            ([(0, 38, 127), (5, 96, 0)], "ABB"),
            ([(0, 38, 127), (1, 96, 0), (5, 97, 0)], "AAC"),
            ([(1, 38, 10), (5, 38, 127), (6, 96, 0)], "CAC"),
            ([(1, 38, 127), (2, 96, 0), (9, 97, 0)], "CAC"),
        ):
            source = select + controls
            copied = [(beat - start + 4 * i, control, value) for i, start in enumerate("ABC".index(n) * 4 for n in order)
                      for beat, control, value in source if start <= beat < start + 4]
            with self.subTest(order=order, controls=controls):
                self.assertEqual(*([m for m in got if m[1] < 98] for got in (self.rearranged(source, list(order)), copied)))

    def test_a_slice_leaves_an_unknown_setting_unselected(self):
        # Stepped with no coarse value: selected, the slice's own steps would move an unknown value.
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.sliced([(101, 0), (100, 0), (96, 0)], inside=[(97, 0)]), [(97, 0)])
            self.assertEqual(self.sliced([(101, 0), (100, 1), (6, 40), (101, 0), (100, 0), (96, 0)], inside=[(97, 0)]),
                             [(101, 0), (100, 1), (6, 40), (101, 127), (100, 127), (97, 0)])
        self.assertEqual([line.split(" is ")[0] for line in err.getvalue().splitlines()],
                         ["Warning: channel 0: RPN 0,0"] * 2)

    def test_an_omitted_selector_byte_is_the_same_number_as_a_reset_one(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            got = self.sliced([(99, 1), (6, 40), (121, 0), (99, 1), (96, 0)])
        self.assertEqual(got, [(121, 0), (99, 1), (98, 127), (6, 40), (96, 0)])
        self.assertEqual(err.getvalue(), "")

    def test_a_slice_leaves_the_selection_the_source_has(self):
        def after(messages, followed=None):
            followed = followed or midi._Parameters()
            for control, value in messages:
                followed.take(midi.ControlEvent(0.0, "control_change", 0, 0, control=control, value=value))
            return followed

        def reached(followed):
            numbers = [127 if half is None else half.value for halves in followed.selected.values() for half in halves]
            return numbers, followed.active if numbers != [127] * 4 else None

        rpn, nrpn = [(101, 0), (100, 1)], [(99, 0), (98, 0)]
        states = ([], [(101, 127), (100, 127)], [(101, 0), (100, 0)], rpn, nrpn, nrpn + rpn, rpn + nrpn, [(101, 0)],
                  rpn + [(121, 0)])
        for both in (rpn + nrpn, nrpn + rpn):
            self.assertEqual(reached(after(both + [(121, 0)]))[0], [127] * 4)
        for wanted, then in itertools.product(states, ([], [(100, 2)], [(98, 2)])):
            receiver, source = midi._Parameters(), after(wanted)
            for c in source.restore():
                receiver.take(c)
            with self.subTest(wanted=wanted, then=then):
                self.assertEqual(reached(after(then, receiver)), reached(after(then, source)))

    def test_a_slice_past_such_a_setting_warns_once_and_names_the_channel(self):
        events = [midi.ControlEvent(beat, "control_change", ch, 0, control=c, value=v) for beat, ch, c, v in
                  [(0, 0, 101, 0), (0, 0, 100, 0), (5, 0, 96, 0), (0, 3, 99, 1), (0, 3, 98, 2), (1, 3, 97, 0),
                   (0, 5, 101, 0), (0, 5, 100, 0), (1, 5, 6, 2), (2, 5, 96, 0),
                   (4, 7, 101, 0), (4, 7, 100, 0), (5, 7, 96, 0), (6, 7, 6, 2)]]
        src, out = self.root / "src.mid", self.root / "out.mid"
        midi.write_midi(doc([midi.Note(b, 1, 60, 90, 0, 0) for b in range(12)], events), src)
        sections = {"A": (0, 1), "B": (1, 2), "C": (2, 3)}

        def said(call, *args):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                call(src, out, *args)
            return err.getvalue().splitlines()

        self.assertEqual([line.split(" is ")[0] for line in said(midi.slice_midi, 2, 3)],
                         [f"Warning: channel {name}" for name in ("0: RPN 0,0", "3: NRPN 1,2")])
        self.assertEqual(said(midi.rearrange_midi, sections, ["B", "B", "A"]), [], "a rearrangement warns of nothing")

    def test_a_private_file_stays_private_while_it_is_rewritten(self):
        if os.name == "nt":
            self.skipTest("POSIX permissions")
        target = self.root / "private.mid"
        song = doc([midi.Note(0, 1, 60, 90, 0, 0)], [])
        self.addCleanup(os.umask, os.umask(0o022))
        midi.write_midi(song, target)
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o644)
        target.chmod(0o600)
        inode = target.stat().st_ino
        midi.write_midi(song, target)
        self.assertEqual((target.stat().st_ino, stat.S_IMODE(target.stat().st_mode)), (inode, 0o600))

    def test_a_section_that_carries_on_sends_nothing_again(self):
        controls = [(0, 101, 0), (0, 100, 0), (1, 7, 90), (2, 96, 0), (6, 96, 0)]
        self.assertEqual(self.rearranged(controls, ["A", "B", "C"]), controls)

    def test_the_selection_in_force_is_restored_for_the_slice(self):
        got = self.sliced([(101, 0), (100, 0), (6, 12), (101, 0), (100, 1)], inside=[(6, 64)])
        self.assertEqual(got, [(101, 0), (100, 0), (6, 12), (101, 0), (100, 1), (6, 64)])

    def test_data_steps_and_a_controller_reset_are_replayed(self):
        got = self.sliced([(101, 0), (100, 0), (6, 2), (96, 0), (96, 0), (121, 0), (6, 50)])
        self.assertEqual(got, [(121, 0), (101, 0), (100, 0), (6, 2), (96, 0), (96, 0), (101, 127), (100, 127)])


class RearrangeCopiesEachSection(unittest.TestCase):
    """As in the public engine before this: a section brings its own messages and nothing set elsewhere."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def check(self, controls, order):
        def read(path):
            return [(c.beat, c.kind, c.channel, c.control, c.value, c.pitch, c.program)
                    for c in midi.read_midi(path).controls]

        notes = [midi.Note(b, 1, 60, 90, 0, 0) for b in range(16)]
        src, out, own = (self.root / name for name in ("src.mid", "out.mid", "own.mid"))
        midi.write_midi(doc(notes, controls), src)
        midi.rearrange_midi(src, out, {name: (i, i + 1) for i, name in enumerate("ABCD")}, list(order))
        starts = [4 * "ABCD".index(name) for name in order]
        copied = [dataclasses.replace(c, beat=4 * i + c.beat - start) for i, start in enumerate(starts)
                  for c in midi.read_midi(src).controls if start <= c.beat < start + 4]
        midi.write_midi(doc([midi.Note(b, 1, 60, 90, 0, 0) for b in range(4 * len(order))], copied), own)
        self.assertEqual(read(out), read(own))
        return [(int(beat), control, value) if kind == "control_change" else (int(beat), kind, program)
                for beat, kind, _, control, value, _, program in read(out)]

    def test_random_files_keep_each_sections_own_messages(self):
        rng = random.Random(7)
        for case in range(150):
            controls = []
            for beat in sorted(rng.randrange(16) for _ in range(rng.randint(1, 16))):
                channel, kind = rng.choice([0, 0, 1]), rng.choice(["control_change"] * 6 + ["program_change", "pitchwheel"])
                if kind == "program_change":
                    controls.append(midi.ControlEvent(beat, kind, channel, 0, program=rng.randrange(4)))
                elif kind == "pitchwheel":
                    controls.append(midi.ControlEvent(beat, kind, channel, 0, pitch=rng.choice([0, 4096])))
                else:
                    controls.append(midi.ControlEvent(
                        beat, kind, channel, 0, control=rng.choice([0, 1, 6, 7, 10, 11, 32, 38, 64, 96, 100, 101, 121]),
                        value=rng.choice([0, 1, 64, 127])))
            with self.subTest(case=case):
                self.check(controls, [rng.choice("ABCD") for _ in range(rng.randint(1, 4))])

    def test_nothing_set_in_a_skipped_bar_follows_a_jump(self):
        def cc(beat, control, value):
            return midi.ControlEvent(beat, "control_change", 0, 0, control=control, value=value)

        program = midi.ControlEvent(0, "program_change", 0, 0, program=5)
        self.assertEqual(self.check([program, cc(5, 0, 1)], "CA"), [(4, "program_change", 5)], "bank")
        self.assertEqual(self.check([cc(5, 101, 0), cc(5, 100, 0), cc(5, 6, 12)], "CA"), [], "bend range")
        self.assertEqual(self.check([cc(5, 64, 127)], "AC"), [], "pedal")
        self.assertEqual(self.check([cc(5, 7, 0)], "CA"), [], "volume")


class LongParameterHistory(unittest.TestCase):
    def test_many_data_steps_are_followed_in_one_pass(self):
        parameters = midi._Parameters()
        for number in (101, 100):
            parameters.take(midi.ControlEvent(0.0, "control_change", 0, control=number, value=0))
        step = midi.ControlEvent(0.0, "control_change", 0, control=96, value=0)
        started = time.monotonic()
        for _ in range(100000):
            parameters.take(step)
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertEqual(len(parameters.restore()), 100002)


class MeterGrid(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_the_implicit_common_time_opening_is_counted(self):
        src = raw_file(self.root / "meters.mid",
                       [(0, ON), (8, meter(3)), (14, meter(4)), (18, OFF)])
        info = midi.inspect_midi(src)
        self.assertEqual((info["total_bars"], info["notes_per_bar"]), (5.0, [1]))
        late = raw_file(self.root / "late.mid", [(0, ON), (8, meter(3)), (14, OFF)])
        self.assertEqual(midi.inspect_midi(late)["total_bars"], 4.0)

    def test_the_last_meter_on_one_tick_wins(self):
        src = raw_file(self.root / "same.mid",
                       [(0, meter(4)), (0, ON), (4, meter(5)), (4, meter(3)), (14, OFF)])
        self.assertEqual(midi.inspect_midi(src)["total_bars"], 4.3333)


class AbcEndings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def tune(self, body):
        out = self.root / "abc.mid"
        midi.abc_to_midi("X:1\nM:4/4\nL:1/8\nK:C\n" + body + "\n", out)
        return midi.read_midi(out).notes

    def test_first_and_second_ending_keeps_every_note(self):
        notes = self.tune("|:C D|[1E F|G A:|2B c|d e|")
        self.assertEqual([n.pitch for n in notes],
                         [60, 62, 64, 65, 67, 69, 60, 62, 71, 72, 74, 76])

    def test_an_ending_label_needs_no_bar_line_before_it(self):
        self.assertEqual([n.pitch for n in self.tune("|: C [1 D :|[2 E |")], [60, 62, 60, 64])
        self.assertEqual([n.pitch for n in self.tune('|: "[1" C D :|')], [60, 62, 60, 62])

    def test_bar_lines_inside_quoted_text_are_not_read(self):
        self.assertEqual([n.pitch for n in self.tune('C "x:|" C|')], [60, 60])
        self.assertEqual([n.pitch for n in self.tune('"|:" C D "[2" E F|')], [60, 62, 64, 65])

    def test_bar_line_ending_form(self):
        notes = self.tune("|:C D|1E F|G A:|2B c|d e|")
        self.assertEqual(len(notes), 12)

    def test_plain_repeat_still_doubles(self):
        self.assertEqual(len(self.tune("|:C D E F:|")), 8)

    def test_a_later_plain_repeat_uses_its_own_pass_count(self):
        notes = self.tune("|:C|[1D|[2E|[3F:| G |:A B:| C|")
        self.assertEqual([n.pitch for n in notes].count(69), 2)
        self.assertEqual([n.pitch for n in notes].count(71), 2)

    def test_implicit_repeat_replays_on_a_fresh_bar(self):
        notes = self.tune("F G A B | ^F G A B :|")
        self.assertEqual([n.pitch for n in notes], [65, 67, 69, 71, 66, 67, 69, 71] * 2)

    def test_each_later_ending_behind_its_own_repeat_sign_plays(self):
        notes = self.tune("|:C|1 D:|2 E:|3 F|]")
        self.assertEqual([n.pitch for n in notes], [60, 62, 60, 64, 60, 65])
        notes = self.tune("|:C|1 D:|2 E:|3 F|| G:|")
        self.assertEqual([n.pitch for n in notes], [60, 62, 60, 64, 60, 65, 67, 67])

    def test_an_implicit_repeat_starts_after_the_double_bar_that_ends_the_last_ending(self):
        notes = self.tune("|:C|1 D:|2 E|F||G:|")
        self.assertEqual([n.pitch for n in notes], [60, 62, 60, 64, 65, 67, 67])

    def test_an_ending_listed_for_several_passes_plays_on_each(self):
        for label in ("1,2", "1-2"):
            notes = self.tune("|:C|" + label + " D:|3 E||")
            self.assertEqual([n.pitch for n in notes], [60, 62, 60, 62, 60, 64], label)
        notes = self.tune("|:C|[1,3 D:|2 E:|")
        self.assertEqual([n.pitch for n in notes], [60, 62, 60, 64, 60, 62])
        notes = self.tune("|:C|1,3 D:|2 E||G|:A:|")
        self.assertEqual([n.pitch for n in notes], [60, 62, 60, 64, 67, 69, 69])

    def test_consecutive_implicit_repeats_keep_their_first_bar(self):
        notes = self.tune("C D :| E F | G A :|")
        self.assertEqual([n.pitch for n in notes], [60, 62, 60, 62, 64, 65, 67, 69, 64, 65, 67, 69])
        notes = self.tune("|:C D :| E F :|")
        self.assertEqual([n.pitch for n in notes], [60, 62, 60, 62, 64, 65, 64, 65])

    def test_many_unclosed_repeats_expand_quickly(self):
        started = time.monotonic()
        midi._expand_abc_repeats("|: C " * 20000 + "D :|")
        self.assertLess(time.monotonic() - started, 5.0)

    def test_an_unnumbered_second_ending_keeps_its_first_bar(self):
        for body in ("|:C|1 D:| E | F |]", "|:C|[1 D:| E | F |]", "C|1 D:| E | F |]"):
            self.assertEqual([n.pitch for n in self.tune(body)], [60, 62, 60, 64, 65], body)
        notes = self.tune("|:C|1 D:| E |:F|1 G:| A |]")
        self.assertEqual([n.pitch for n in notes], [60, 62, 60, 64, 65, 67, 65, 69])

    def test_endings_that_do_not_fit_their_repeat_leave_no_bar_out(self):
        for body in ("|C:|1 D", "|:C:|1 D|", "|3 C:|2 D"):
            self.assertEqual(set(n.pitch for n in self.tune(body)), {60, 62}, body)

    def test_chords_still_parse(self):
        notes = self.tune("[CEG]2 z |")
        self.assertEqual(sorted(n.pitch for n in notes), [60, 64, 67])


class AbcFields(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, abc):
        out = self.root / "abc.mid"
        midi.abc_to_midi(abc, out)
        return out

    def test_lyric_line_is_not_music(self):
        out = self.write("X:1\nM:4/4\nL:1/8\nK:C\nC D E F |\nw: C D E F\n")
        notes = midi.read_midi(out).notes
        self.assertEqual(len(notes), 4)
        self.assertAlmostEqual(max(n.start_beat + n.dur_beat for n in notes), 2.0, places=3)

    def test_minor_key_spelled_with_a_space(self):
        out = self.write("X:1\nM:4/4\nL:1/8\nK:A minor\nC D E F |\n")
        self.assertEqual([n.pitch for n in midi.read_midi(out).notes], [60, 62, 64, 65])

    def test_tempo_field_without_equals_sign(self):
        out = self.write("X:1\nM:4/4\nL:1/8\nQ:1/4 120\nK:C\nC D E F |\n")
        self.assertEqual(midi.inspect_midi(out)["bpm"], 120.0)


class FromJsonValidation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def expect(self, payload, field):
        with self.assertRaises(ValueError) as ctx:
            midi.from_json(payload, self.root / "bad.mid")
        self.assertIn(field, str(ctx.exception))

    def test_out_of_range_note_fields(self):
        rows = [("pitch", {"beat": 0, "dur": 1, "pitch": 200, "vel": 90}),
                ("vel", {"beat": 0, "dur": 1, "pitch": 60, "vel": 0}),
                ("ch", {"beat": 0, "dur": 1, "pitch": 60, "vel": 90, "ch": 99})]
        for field, row in rows:
            with self.subTest(field=field):
                self.expect({"notes": [row]}, field)

    def test_tempo_map_positions(self):
        note = [[0, 60, 1, 90]]
        for entry in ([-2, 60], {"beat": -1, "bpm": 60}, [float("nan"), 60], [float("inf"), 60], [], "x"):
            for unit in ("beats", "seconds"):
                with self.subTest(entry=entry, unit=unit):
                    self.expect({"notes": note, "unit": unit, "tempo_map": [entry]}, "tempo_map")

    def test_invalid_document_fields(self):
        self.expect({"ticks_per_beat": 0, "notes": []}, "ticks_per_beat")
        self.expect({"bpm": 0, "notes": []}, "bpm")
        self.expect({"bpm": -120, "notes": []}, "bpm")
        self.expect({"time_signature": [4, 3], "notes": []}, "time_signature")

    def test_fractions_and_booleans_are_not_integers(self):
        self.expect({"ticks_per_beat": 960.9, "notes": []}, "ticks_per_beat")
        self.expect({"time_signature": [4, 4.5], "notes": []}, "time_signature denominator")
        self.expect({"notes": [{"beat": 0, "pitch": 60.5}]}, "pitch")
        self.expect({"notes": [{"beat": 0, "pitch": 60, "vel": True}]}, "velocity")
        self.expect({"notes": [{"beat": 0, "pitch": float("inf")}]}, "pitch")

    def test_out_of_range_controls(self):
        self.expect({"notes": [], "cc": [{"beat": 0, "ch": 0, "control": 200, "value": 10}]}, "control")
        self.expect({"notes": [], "programs": [{"beat": 0, "ch": 0, "program": 300}]}, "program")
        self.expect({"notes": [], "wheel": [{"beat": 0, "ch": 0, "pitch": 99999}]}, "pitch")

    def test_more_than_256_tracks_round_trip(self):
        out, again = self.root / "many.mid", self.root / "again.mid"
        payload = {"notes": [{"beat": 0, "dur": 1, "pitch": 60, "track": n} for n in range(1, 301)],
                   "cc": [{"beat": 0, "control": 7, "value": 90, "track": 300}],
                   "programs": [{"beat": 0, "program": 24, "track": 300}],
                   "wheel": [{"beat": 0, "pitch": 100, "track": 300}]}
        midi.from_json(payload, out)
        midi.from_json(midi.to_json_dict(out), again)
        self.assertEqual(len(mido.MidiFile(str(again)).tracks), len(mido.MidiFile(str(out)).tracks))

    def test_valid_payload_still_writes(self):
        out = self.root / "ok.mid"
        midi.from_json({"bpm": 120, "notes": [{"beat": 0, "dur": 1, "pitch": 60, "vel": 90, "ch": 9}]}, out)
        self.assertEqual([(n.pitch, n.channel) for n in midi.read_midi(out).notes], [(60, 9)])


class TempoEntries(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "out.mid"

    def test_the_later_of_two_changes_on_one_tick_wins(self):
        midi.from_json({"bpm": 120, "tempo_map": [[2.0, 60], [1.99999, 240]]}, self.out)
        tempos = [bpm for _beat, bpm in midi.to_json_dict(self.out)["tempo_map"]]
        self.assertEqual(tempos[-1], 60.0)

    def test_a_change_without_a_bpm_is_named(self):
        for entry in ([4], [4, None], {"beat": 4}):
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, "tempo_map"):
                midi.from_json({"tempo_map": [[0, 120], entry]}, self.out)

    def test_an_exported_long_beat_unit_imports_again(self):
        mid = mido.MidiFile(ticks_per_beat=480)
        mid.tracks.append(mido.MidiTrack([mido.MetaMessage("time_signature", numerator=1, denominator=256)]))
        mid.save(str(self.out))
        midi.from_json(midi.to_json_dict(self.out), self.out)
        self.assertEqual(midi.to_json_dict(self.out)["time_signature"], [1, 256])


class InspectMixedMeter(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_a_repeated_time_signature_does_not_split_a_bar(self):
        src = raw_file(self.root / "again.mid",
                       [(0, meter(4)), (0, ON), (4, meter(3)), (5, meter(3)), (7, meter(5)), (12, OFF)])
        info = midi.inspect_midi(src)
        self.assertEqual((info["total_bars"], info["notes_per_bar"]), (3.0, [1]))

    def test_a_part_filled_last_bar_counts_as_part_of_a_bar(self):
        src = raw_file(self.root / "part.mid", [(0, meter(4)), (0, ON), (4, meter(3)), (5.5, OFF)])
        self.assertEqual(midi.inspect_midi(src)["total_bars"], 1.5)

    def test_bar_count_follows_a_time_signature_change(self):
        mid = mido.MidiFile(type=1, ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
        tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        tr.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
        tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480 * 4))
        tr.append(mido.MetaMessage("time_signature", numerator=3, denominator=4, time=0))
        tr.append(mido.Message("note_on", channel=0, note=62, velocity=90, time=0))
        tr.append(mido.Message("note_off", channel=0, note=62, velocity=0, time=480 * 3))
        tr.append(mido.MetaMessage("end_of_track", time=0))
        src = self.root / "meter.mid"
        mid.save(str(src))
        info = midi.inspect_midi(src)
        self.assertEqual(info["time_signature"], [4, 4])
        self.assertEqual(info["total_bars"], 2.0)
        self.assertEqual(info["notes_per_bar"], [1, 1])

    def test_single_meter_bar_count_is_unchanged(self):
        src = self.root / "plain.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0), midi.Note(8, 1, 62, 90, 0, 0)]), src)
        info = midi.inspect_midi(src)
        self.assertEqual(info["total_bars"], 2.25)
        self.assertEqual(info["notes_per_bar"], [1, 0, 1])


class AtomicWrite(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_failed_write_keeps_the_previous_file(self):
        target = self.root / "a.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        before = target.read_bytes()
        with patch.object(mido.MidiFile, "_save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["a.mid"])

    def test_failed_to_json_keeps_the_previous_file(self):
        src = self.root / "a.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), src)
        target = self.root / "a.json"
        target.write_text("keep", encoding="utf-8")
        with patch("json.dumps", side_effect=ValueError("cannot encode")):
            with self.assertRaises(ValueError):
                midi.main(["to-json", str(src), str(target)])
        self.assertEqual(target.read_text(encoding="utf-8"), "keep")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["a.json", "a.mid"])

    def test_a_file_saved_under_a_new_name_meanwhile_is_not_replaced(self):
        target = self.root / "new.mid"
        real = mido.MidiFile.save

        def saved_meanwhile(*args, **kwargs):
            target.write_bytes(b"theirs")
            return real(*args, **kwargs)

        with patch.object(mido.MidiFile, "save", saved_meanwhile):
            with self.assertRaises(FileExistsError):
                midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertEqual(target.read_bytes(), b"theirs")
        self.assertEqual([p.name for p in self.root.iterdir()], ["new.mid"])

    @unittest.skipIf(os.name == "nt", "Windows does not let another program remove an open file")
    def test_a_file_recreated_under_the_name_meanwhile_is_not_overwritten(self):
        target = self.root / "a.mid"
        real = mido.MidiFile.save

        def recreated_meanwhile(*args, **kwargs):  # removed first, so its number is free to be given again
            target.unlink()
            target.write_bytes(b"theirs")
            return real(*args, **kwargs)

        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        with patch.object(mido.MidiFile, "save", recreated_meanwhile):
            with self.assertRaisesRegex(OSError, "replaced while saving"):
                midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertEqual(target.read_bytes(), b"theirs")

    @unittest.skipIf(os.name == "nt", "making a link needs extra rights on Windows")
    def test_a_link_to_a_missing_file_never_overwrites_one_created_meanwhile(self):
        real_file, link = self.root / "real.mid", self.root / "link.mid"
        link.symlink_to(real_file)
        real = mido.MidiFile.save

        def created_meanwhile(*args, **kwargs):
            real_file.write_bytes(b"theirs")
            return real(*args, **kwargs)

        with patch.object(mido.MidiFile, "save", created_meanwhile):
            with self.assertRaises(FileExistsError):
                midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), link)
        self.assertEqual(real_file.read_bytes(), b"theirs")
        real_file.unlink()
        midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), link)
        self.assertTrue(link.is_symlink())
        self.assertEqual(midi.read_midi(real_file).notes[0].pitch, 72)

    @unittest.skipIf(os.name == "nt", "making a link needs extra rights on Windows")
    def test_a_link_to_a_missing_file_pointed_elsewhere_meanwhile_is_not_followed_blindly(self):
        first, second, link = self.root / "a.mid", self.root / "b.mid", self.root / "link.mid"
        link.symlink_to(first)
        real = mido.MidiFile.save

        def pointed_elsewhere(*args, **kwargs):
            link.unlink()
            link.symlink_to(second)
            return real(*args, **kwargs)

        with patch.object(mido.MidiFile, "save", pointed_elsewhere):
            with self.assertRaisesRegex(OSError, "replaced while saving"):
                midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), link)
        self.assertFalse(first.exists() or second.exists())

        link.unlink()
        link.symlink_to(first)
        real_open = Path.open

        def pointed_elsewhere_late(path, mode="r", *args, **kwargs):
            if mode == "xb":  # after the last look at the link, before the file is made
                link.unlink()
                link.symlink_to(second)
            return real_open(path, mode, *args, **kwargs)

        with patch.object(Path, "open", pointed_elsewhere_late):
            with self.assertRaises(OSError):
                midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), link)
        self.assertFalse(first.exists())  # a new file appears whole or not at all
        self.assertFalse(second.exists())

    @unittest.skipIf(os.name == "nt", "Windows does not let another program replace an open file")
    def test_a_file_swapped_in_under_the_name_meanwhile_is_not_overwritten(self):
        target = self.root / "a.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        real = mido.MidiFile.save

        def saved_meanwhile(*args, **kwargs):  # another program saves through a temporary file
            other = self.root / "other"
            other.write_bytes(b"theirs")
            os.replace(other, target)
            return real(*args, **kwargs)

        with patch.object(mido.MidiFile, "save", saved_meanwhile):
            with self.assertRaisesRegex(OSError, "replaced while saving"):
                midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertEqual(target.read_bytes(), b"theirs")

    def test_a_folder_that_allows_no_new_files_still_takes_a_rewrite(self):
        if os.name == "nt" or os.geteuid() == 0:
            self.skipTest("needs POSIX permissions that apply to the caller")
        target = self.root / "a.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        self.root.chmod(0o500)
        self.addCleanup(self.root.chmod, 0o700)
        midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertEqual(midi.read_midi(target).notes[0].pitch, 72)


class AbcHostileRepeat(unittest.TestCase):
    """A hostile ending count must fail fast, never spin inside the Studio helper."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def hostile(self, body, timeout=20):
        abc = "X:1\nM:4/4\nL:1/8\nK:C\n" + body + "\n"
        script = self.root / "child.py"
        script.write_text(
            "import sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, " + repr(str(ROOT / "Tools")) + ")\n"
            "import midi_ops\n"
            "try:\n"
            "    midi_ops.abc_to_midi(" + repr(abc) + ", Path(sys.argv[1]))\n"
            "    print(\"WROTE\")\n"
            "except Exception as exc:\n"
            "    print(\"ERR \" + type(exc).__name__ + \": \" + str(exc))\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-B", str(script), str(self.root / "out.mid")],
            capture_output=True, text=True, timeout=timeout,
        )
        return proc.stdout.strip()

    def test_hostile_ending_number_fails_fast(self):
        out = self.hostile("|:C|[999999999D:|")
        self.assertTrue(out.startswith("ERR ValueError"), out)
        self.assertIn("ending", out.lower())

    def test_many_endings_fail_fast(self):
        body = "|:C|" + "".join(f"[{i}D|" for i in range(1, 41)) + ":|"
        out = self.hostile(body)
        self.assertTrue(out.startswith("ERR ValueError"), out)
        self.assertIn("ending", out.lower())

    def test_three_endings_still_play(self):
        out = self.root / "three.mid"
        midi.abc_to_midi("X:1\nM:4/4\nL:1/8\nK:C\n|:C|[1D|[2E|[3F:|\n", out)
        self.assertEqual([n.pitch for n in midi.read_midi(out).notes], [60, 62, 60, 64, 60, 65])


class InspectBarGridBound(unittest.TestCase):
    """A crafted meter must be refused, never expanded into millions of bars."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def crafted(self, denominator):
        mid = mido.MidiFile(type=1, ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
        tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        tr.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
        tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480 * 4))
        tr.append(mido.MetaMessage("time_signature", numerator=1, denominator=denominator, time=0))
        tr.append(mido.Message("note_on", channel=0, note=62, velocity=90, time=0))
        tr.append(mido.Message("note_off", channel=0, note=62, velocity=0, time=480))
        tr.append(mido.MetaMessage("end_of_track", time=0))
        src = self.root / f"meter_{denominator}.mid"
        mid.save(str(src))
        return src

    def test_absurd_meter_is_refused_fast(self):
        for denominator in (2 ** 20, 2 ** 22):
            with self.subTest(denominator=denominator):
                src = self.crafted(denominator)
                start = time.monotonic()
                with self.assertRaises(ValueError) as ctx:
                    midi.inspect_midi(src)
                self.assertIn("Bar grid", str(ctx.exception))
                self.assertLess(time.monotonic() - start, 5.0)


class AbcTempoField(unittest.TestCase):
    """A Q: field must never produce a file midi_ops cannot read back."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_zero_tempo_is_refused(self):
        out = self.root / "zero.mid"
        with self.assertRaises(ValueError) as ctx:
            midi.abc_to_midi("X:1\nM:4/4\nL:1/8\nQ:1/4 0\nK:C\nC D E F |\n", out)
        self.assertIn("Q:", str(ctx.exception))
        self.assertFalse(out.exists())

    def test_absurd_tempo_is_refused(self):
        out = self.root / "huge.mid"
        with self.assertRaises(ValueError) as ctx:
            midi.abc_to_midi("X:1\nM:4/4\nL:1/8\nQ:1/4 999999999999\nK:C\nC D E F |\n", out)
        self.assertIn("Q:", str(ctx.exception))
        self.assertFalse(out.exists())

    def test_valid_tempo_reads_back(self):
        out = self.root / "ok.mid"
        midi.abc_to_midi("X:1\nM:4/4\nL:1/8\nQ:1/4 240\nK:C\nC D E F |\n", out)
        self.assertEqual(midi.inspect_midi(out)["bpm"], 240.0)


class ReplaceOpenTarget(unittest.TestCase):
    """A target another program blocks fails loudly and is left as it was."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_open_target_fails_with_a_clear_message(self):
        target = self.root / "a.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        before = target.read_bytes()
        with patch("os.open", side_effect=PermissionError(13, "Permission denied")):
            with self.assertRaises(PermissionError) as ctx:
                midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertIn("open in another program", str(ctx.exception))
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["a.mid"])

    @unittest.skipUnless(sys.platform == "win32", "Windows-only open-handle behaviour")
    def test_a_file_held_open_for_reading_is_still_rewritten(self):
        target = self.root / "c.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        with open(target, "rb"):
            midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertEqual([n.pitch for n in midi.read_midi(target).notes], [72])

    def test_rewrite_preserves_the_existing_file_mode(self):
        if sys.platform == "win32":
            self.skipTest("Windows has no 0600 file mode")
        target = self.root / "mode.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        os.chmod(target, 0o600)
        midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)

    def test_transpose_write_is_atomic(self):
        src = self.root / "src.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), src)
        out = self.root / "out.mid"
        out.write_bytes(b"previous")
        with patch.object(mido.MidiFile, "_save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                midi.transpose_midi(src, out, 1)
        self.assertEqual(out.read_bytes(), b"previous")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["out.mid", "src.mid"])

    def test_transpose_takes_an_output_path_given_as_text(self):
        src = self.root / "src.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), src)
        out = str(self.root / "new" / "out.mid")
        self.assertEqual(midi.transpose_midi(src, out, 1), out)
        self.assertEqual([n.pitch for n in midi.read_midi(Path(out)).notes], [61])


class InspectMeterMapBound(unittest.TestCase):
    """A crafted meter map is refused; a long legitimate piece still reads."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def crafted(self, meters):
        mid = mido.MidiFile(type=1, ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
        for _ in range(meters):
            tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=1))
        tr.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
        tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
        tr.append(mido.MetaMessage("end_of_track", time=0))
        src = self.root / f"meters_{meters}.mid"
        mid.save(str(src))
        return src

    def piece(self, bars, change=True):
        """A real piece: one bar per meter event, alternating 4/4 and 3/4 when it changes."""
        mid = mido.MidiFile(type=1, ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
        for i in range(bars):
            num = 4 if (not change or i % 2 == 0) else 3
            tr.append(mido.MetaMessage("time_signature", numerator=num, denominator=4, time=0))
            tr.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
            tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480 * num))
        tr.append(mido.MetaMessage("end_of_track", time=0))
        src = self.root / f"piece_{bars}_{int(change)}.mid"
        mid.save(str(src))
        return src

    def test_long_changing_meter_piece_still_reads(self):
        info = midi.inspect_midi(self.piece(1200))
        self.assertEqual(info["total_bars"], 1200.0)

    def test_redundant_meter_per_bar_song_still_reads(self):
        info = midi.inspect_midi(self.piece(1001, change=False))
        self.assertEqual(info["total_bars"], 1001.0)

    def test_largest_accepted_meter_map_reads(self):
        midi.inspect_midi(self.crafted(50000))

    def test_crafted_meter_map_is_refused_fast(self):
        src = self.crafted(100000)
        start = time.monotonic()
        with self.assertRaises(ValueError) as ctx:
            midi.inspect_midi(src)
        self.assertIn("Meter map", str(ctx.exception))
        self.assertLess(time.monotonic() - start, 5.0)


class AbcExpansionBound(unittest.TestCase):
    """The total expansion work is bounded, not only the number of passes."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def maximum_body(self):
        script = self.root / "child.py"
        script.write_text(
            "import sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, " + repr(str(ROOT / "Tools")) + ")\n"
            "import midi_ops\n"
            "filler = (\"C D E F |\" * 26000)[:199000]\n"
            "body = \"|:\" + filler + \"\".join(\"[%dD E F G|\" % i for i in range(1, 8)) + \"[8D E F G:|\"\n"
            "abc = \"X:1\\nM:4/4\\nL:1/8\\nK:C\\n\" + body + \"\\n\"\n"
            "try:\n"
            "    midi_ops.abc_to_midi(abc, Path(sys.argv[1]))\n"
            "    print(\"WROTE\")\n"
            "except Exception as exc:\n"
            "    print(\"ERR \" + type(exc).__name__ + \": \" + str(exc))\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-B", str(script), str(self.root / "out.mid")],
            capture_output=True, text=True, timeout=60,
        )
        return proc.stdout.strip()

    def test_maximum_body_with_eight_endings_fails_fast(self):
        out = self.maximum_body()
        self.assertTrue(out.startswith("ERR ValueError"), out)
        self.assertIn("expand", out.lower())

    def test_large_legal_expansion_still_works(self):
        out = self.root / "big.mid"
        body = "|:" + ("C D E F |" * 1999) + "C D E F:|"
        midi.abc_to_midi("X:1\nM:4/4\nL:1/8\nK:C\n" + body + "\n", out)
        self.assertEqual(len(midi.read_midi(out).notes), 16000)


class ReplaceBlockerCases(unittest.TestCase):
    """An open handle, a read-only file and a missing permission each get their own answer."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_read_only_target_is_named_and_not_retried(self):
        target = self.root / "ro.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        before = target.read_bytes()
        self.addCleanup(lambda: os.chmod(target, stat.S_IWRITE | stat.S_IREAD) if target.exists() else None)
        os.chmod(target, stat.S_IREAD)
        real = os.replace
        calls = []

        def counting(src, dst):
            calls.append(dst)
            return real(src, dst)

        with patch("os.replace", side_effect=counting):
            with self.assertRaises(PermissionError) as ctx:
                midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertIn("read-only", str(ctx.exception))
        self.assertEqual(len(calls), 0)
        self.assertEqual(target.read_bytes(), before)

    def test_missing_permission_is_named_and_not_retried(self):
        target = self.root / "acl.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        before = target.read_bytes()
        with patch("os.open", side_effect=PermissionError(13, "Permission denied")) as write, \
                patch("os.access", return_value=False):
            with self.assertRaises(PermissionError) as ctx:
                midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertIn("permission", str(ctx.exception).lower())
        self.assertNotIn("open in another program", str(ctx.exception))
        self.assertEqual(write.call_count, 1)
        self.assertEqual(target.read_bytes(), before)

    def test_a_holder_that_denies_writing_is_not_reported_as_missing_permission(self):
        target = self.root / "held.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        before = target.read_bytes()
        with patch("os.open", side_effect=PermissionError(13, "held")), \
                patch.object(midi, "_windows_access", return_value="open"):
            with self.assertRaises(PermissionError) as ctx:
                midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertIn("another program", str(ctx.exception))
        self.assertEqual(target.read_bytes(), before)

    def test_an_owner_without_the_write_bit_is_refused_though_others_have_it(self):
        if os.name == "nt" or os.geteuid() == 0:
            self.skipTest("needs POSIX permissions that apply to the caller")
        target = self.root / "group.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        before = target.read_bytes()
        target.chmod(0o466)
        with self.assertRaises(PermissionError):
            midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertEqual(target.read_bytes(), before)

    def test_the_longest_file_name_can_be_saved_and_saved_again(self):
        if os.name == "nt":
            self.skipTest("Windows limits the whole path first")
        for length in (242, 255):
            target = self.root / ("n" * (length - 4) + ".mid")
            for pitch in (60, 72):
                midi.write_midi(doc([midi.Note(0, 1, pitch, 90, 0, 0)]), target)
                self.assertEqual(midi.read_midi(target).notes[0].pitch, pitch)
        self.assertEqual(sorted(len(name) for name in os.listdir(self.root)), [242, 255])

    def test_a_rewrite_keeps_the_group_that_could_read_the_file(self):
        others = [group for group in os.getgroups() if group != os.getegid()] if os.name != "nt" else []
        if not others:
            self.skipTest("needs POSIX and a second group")
        target = self.root / "shared.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        os.chown(target, -1, others[0])
        target.chmod(0o640)
        inode = target.stat().st_ino
        midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        kept = target.stat()
        self.assertEqual((kept.st_ino, kept.st_gid, stat.S_IMODE(kept.st_mode)), (inode, others[0], 0o640))


    @unittest.skipUnless(hasattr(os, "setxattr"), "needs Linux access lists")
    def test_a_rewrite_leaves_access_lists_as_they_were(self):
        def acl(*entries):  # Linux's stored form: version 2, then (tag, permissions, user or group)
            return struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *entry) for entry in entries)

        unset = 0xFFFFFFFF
        # The owner and one named person read and write; the file's group gets nothing.
        named = acl((1, 6, unset), (2, 6, 65534), (4, 0, unset), (0x10, 6, unset), (0x20, 0, unset))
        target = self.root / "shared.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        try:
            os.setxattr(target, "system.posix_acl_access", named)
        except OSError:
            self.skipTest("this file system has no access lists")
        midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        self.assertEqual(os.getxattr(target, "system.posix_acl_access"), named)
        self.assertEqual(midi.read_midi(target).notes[0].pitch, 72)

        # A folder that hands new files an access list must not add it to a file that has none.
        os.removexattr(target, "system.posix_acl_access")
        target.chmod(0o640)
        os.setxattr(self.root, "system.posix_acl_default", named)
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        self.assertNotIn("system.posix_acl_access", os.listxattr(target))
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
        self.assertEqual(os.listdir(self.root), ["shared.mid"])

    def test_directory_target_is_named_and_not_retried(self):
        target = self.root / "dir.mid"
        target.mkdir()
        calls = []

        def denied(src, dst):
            calls.append(dst)
            raise PermissionError(13, "Permission denied")

        with patch("os.replace", side_effect=denied):
            with self.assertRaises(PermissionError) as ctx:
                midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        self.assertIn("directory", str(ctx.exception).lower())
        self.assertEqual(len(calls), 0)

    @unittest.skipUnless(sys.platform == "win32", "needs icacls and a real deny-DELETE ACL")
    def test_a_deny_delete_acl_does_not_stop_a_rewrite(self):
        target = self.root / "deny.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), target)
        user = os.environ.get("USERNAME", "")
        # Writing where the file is needs no right to delete it, as in the public engine.
        denies = [subprocess.run(["icacls", str(path), "/deny", f"{user}:({right})"],
                                 capture_output=True, text=True, errors="replace")
                  for path, right in ((target, "DE"), (self.root, "DC"))]
        if any(d.returncode != 0 for d in denies):
            self.skipTest("icacls could not set a deny-DELETE ACL: " + denies[0].stdout + denies[0].stderr)
        for path in (target, self.root):
            self.addCleanup(subprocess.run, ["icacls", str(path), "/reset"],
                            capture_output=True, text=True, errors="replace")
        midi.write_midi(doc([midi.Note(0, 1, 72, 90, 0, 0)]), target)
        for path in (target, self.root):
            subprocess.run(["icacls", str(path), "/reset"], capture_output=True, text=True, errors="replace")
        self.assertEqual([n.pitch for n in midi.read_midi(target).notes], [72])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["deny.mid"])


class LaterReviewCases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_slice_keeps_the_latest_controller_update_last(self):
        for updates in ([(64, 127), (121, 0), (64, 127)], [(121, 0), (64, 127), (121, 0)]):
            src, out = self.root / "src.mid", self.root / "slice.mid"
            midi.write_midi(doc([midi.Note(4, 1, 60, 90, 0, 0)],
                                [midi.ControlEvent(float(beat), "control_change", 0, 0, control=c, value=v)
                                 for beat, (c, v) in enumerate(updates)]), src)
            midi.slice_midi(src, out, 1, 2)
            got = [(c.control, c.value) for c in midi.read_midi(out).controls]
            self.assertEqual(got, updates[1:])

    def test_notes_given_in_seconds_keep_their_times_through_a_tempo_map(self):
        out = self.root / "seconds.mid"
        midi.from_json({"unit": "seconds", "bpm": 120, "tempo_map": [[0, 120], [4, 60]],
                        "notes": [[3, 60, 2, 90], [6, 62, 1, 90]], "cc": [{"beat": 5, "control": 7, "value": 9}]}, out)
        at, seen = 0.0, []
        for msg in mido.MidiFile(out):
            at += msg.time
            if msg.type in ("note_on", "note_off", "control_change"):
                seen.append((msg.type, round(at, 3)))
        self.assertEqual(sorted(seen, key=lambda item: (item[1], item[0])),
                         [("note_on", 3.0), ("control_change", 5.0), ("note_off", 5.0),
                          ("note_on", 6.0), ("note_off", 7.0)])

    def test_a_repeated_meter_event_keeps_the_fraction_of_the_last_bar(self):
        src = self.root / "meter.mid"
        midi.write_midi(doc([midi.Note(0, 6, 60, 90, 0, 0)]), src)
        mid = mido.MidiFile(src)
        mid.type = 1
        mid.tracks.append(mido.MidiTrack([
            mido.MetaMessage("time_signature", numerator=4, denominator=4, time=4 * mid.ticks_per_beat),
            mido.MetaMessage("end_of_track", time=0)]))
        mid.save(src)
        self.assertEqual(midi.inspect_midi(src)["total_bars"], 1.5)

    def test_a_word_after_the_tonic_that_is_no_mode_keeps_the_written_key(self):
        out = self.root / "key.mid"
        for key, pitches in (("Gb treble", [71, 65]), ("C# clef=bass", [73, 66]), ("Cb middle=d", [71, 64])):
            midi.abc_to_midi("X:1\nL:1/4\nK:" + key + "\nc F\n", out)
            self.assertEqual([n.pitch for n in midi.read_midi(out).notes], pitches, key)

    def test_slice_carries_one_state_per_channel_when_tracks_share_it(self):
        src, out = self.root / "src.mid", self.root / "slice.mid"
        mid = mido.MidiFile(type=1, ticks_per_beat=480)
        for events in (((0, mido.Message("program_change", program=2)), (3, mido.Message("program_change", program=93))),
                       ((0, mido.Message("program_change", program=4)), (4, mido.Message("note_on", note=60, velocity=90)),
                        (5, mido.Message("note_off", note=60)))):
            track, at = mido.MidiTrack(), 0
            for beat, message in events:
                track.append(message.copy(time=beat * 480 - at))
                at = beat * 480
            mid.tracks.append(track)
        mid.save(src)
        midi.slice_midi(src, out, 1, 2)
        programs = [message.program for message in mido.merge_tracks(mido.MidiFile(out).tracks)
                    if message.type == "program_change"]
        self.assertEqual(programs, [93])

    def test_slice_keeps_bank_order_when_the_selects_sit_on_other_tracks(self):
        src, out = self.root / "src.mid", self.root / "slice.mid"
        mid = mido.MidiFile(type=1, ticks_per_beat=480)
        for events in (((2, mido.Message("control_change", control=32, value=114)),
                        (4, mido.Message("note_on", note=60, velocity=90)), (5, mido.Message("note_off", note=60))),
                       ((0, mido.Message("control_change", control=32, value=106)),
                        (1, mido.Message("program_change", program=5)))):
            track, at = mido.MidiTrack(), 0
            for beat, message in events:
                track.append(message.copy(time=beat * 480 - at))
                at = beat * 480
            mid.tracks.append(track)
        mid.save(src)
        midi.slice_midi(src, out, 1, 2)
        state = [message.program if message.type == "program_change" else message.value
                 for message in mido.merge_tracks(mido.MidiFile(out).tracks)
                 if message.type in ("program_change", "control_change")]
        self.assertEqual(state, [106, 5, 114])

    def test_state_from_several_tracks_plays_in_the_order_it_was_set(self):
        cc = midi.ControlEvent
        for controls, expected in (
            # a reset, then sustain on, and an earlier-numbered track repeating it later
            ([cc(1, "control_change", 0, 1, control=121, value=0), cc(2, "control_change", 0, 1, control=64, value=127),
              cc(3, "control_change", 0, 0, control=64, value=127)], [(121, 0), (64, 127)]),
            # a change at the cut on a lower track than the state it replaces
            ([cc(1, "control_change", 0, 1, control=7, value=10), cc(4, "control_change", 0, 0, control=7, value=90)],
             [(7, 10), (7, 90)]),
        ):
            src, out = self.root / "src.mid", self.root / "out.mid"
            midi.write_midi(doc([midi.Note(5, 1, 60, 90, 0, 0), midi.Note(5, 1, 62, 90, 1, 1)], controls), src)
            midi.slice_midi(src, out, 1, 2)
            played = [(m.control, m.value) for m in mido.merge_tracks(mido.MidiFile(out).tracks)
                      if m.type == "control_change"]
            self.assertEqual(played, expected)

    @unittest.skipIf(os.name == "nt", "links and device files need POSIX")
    def test_outputs_that_are_links_or_devices_are_written_through(self):
        src = self.root / "src.mid"
        midi.write_midi(doc([midi.Note(0, 1, 60, 90, 0, 0)]), src)
        real, link = self.root / "real.mid", self.root / "link.mid"
        real.write_bytes(b"old")
        link.symlink_to(real)
        midi.transpose_midi(src, link, 2)
        self.assertTrue(link.is_symlink())
        self.assertEqual([n.pitch for n in midi.read_midi(real).notes], [62])
        midi.slice_midi(src, link, 0, 1)
        self.assertTrue(link.is_symlink())
        self.assertEqual([n.pitch for n in midi.read_midi(real).notes], [60])
        for argv in (["slice", str(src), os.devnull, "--from-bar", "0", "--to-bar", "1"],
                     ["to-json", str(src), os.devnull]):
            with contextlib.redirect_stdout(io.StringIO()):
                midi.main(argv)


if __name__ == "__main__":
    unittest.main()
