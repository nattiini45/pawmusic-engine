"""What a hosted plug-in is told and what comes back, through the song's own render path.

The plug-ins are variants of tests/pawtest_plugin.cpp. With -DPAWTEST_SONG the right channel carries the
tempo, meter, play state, position, bar and loop the host told it, sample by sample, so a wrong or late
value shows on the sample it belongs to.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess as sp
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mido
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

import daw
import midi_ops
import plugin_host
import plugin_paths
import project
import vst_host

S = 48000
BPM = 90.0
BAR = 96000  # 3/4 at 90 bpm
BEAT = 32000
MODES = ("in-process", "process")


def build(folder: Path, name: str, *flags: str) -> Path:
    bundle = folder / (name + ".vst3")
    binary = bundle / "Contents" / plugin_paths._bundle_arch() / (name + (".vst3" if os.name == "nt" else ".so"))
    binary.parent.mkdir(parents=True)
    command = [*plugin_host._compiler(), "-std=c++17", "-O1", "-shared", "-fPIC", "-I",
               str(ROOT / "Tools/pawhost/vst3"), *flags, str(ROOT / "tests/pawtest_plugin.cpp"),
               str(ROOT / "Tools/pawhost/vst3/pluginterfaces/base/coreiids.cpp"), "-o", str(binary)]
    done = sp.run(command, capture_output=True, text=True, timeout=900)
    if done.returncode:
        raise RuntimeError(done.stderr[-2000:])
    return bundle


def binary_of(bundle: Path) -> Path:
    return plugin_paths.bundle_payload(bundle)


class Told(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name).resolve()
        cls.synth = build(cls.folder, "PawTestSong", "-DPAWTEST_SONG")
        cls.effect = build(cls.folder, "PawTestSongFx", "-DPAWTEST_SONG", "-DPAWTEST_EFFECT")
        cls.late = build(cls.folder, "PawTestLate", "-DPAWTEST_LATE")
        cls.buses = build(cls.folder, "PawTestBuses", "-DPAWTEST_EFFECT", "-DPAWTEST_BUSES")
        cls.trust = patch.dict(os.environ, {"PAWMUSIC_TRUSTED_PLUGIN_DIRS": json.dumps([str(cls.folder)])})
        cls.trust.start()

    @classmethod
    def tearDownClass(cls):
        cls.trust.stop()
        cls.tmp.cleanup()

    # ---- songs ---------------------------------------------------------

    def song(self, loop=None, bars=4) -> Path:
        root = Path(tempfile.mkdtemp(dir=self.folder)) / "Song"
        project.init_song(root, name="Told", bpm=BPM, key="C", bars=bars)
        data = project.load_song(root)
        data["time_signature"] = [3, 4]
        data["master"].update(ceiling_db=None, tail_pad_s=0)
        if loop:
            data["loop"] = {"enabled": True, "start_bar": loop[0], "end_bar": loop[1], "tail_wrap_s": 0}
        project.save_song(root, data)
        return root

    def midi(self, root, plugin, *, beats=(3.0,), params=None, state=None, **track):
        midi_ops.from_json({"bpm": BPM, "notes": [{"beat": b, "dur": 0.5, "pitch": 60, "vel": 127} for b in beats]},
                           root / "midi/lead.mid")
        engine = {"type": "vst3", "path": str(plugin), "params": params or {}}
        if state:
            engine["state"] = state
        project.add_track(root, "lead", "midi", "midi/lead.mid", engine=engine, **track)

    def audio(self, root, fx, *, bars=4, **track) -> np.ndarray:
        noise = np.random.default_rng(3).uniform(-0.25, 0.25, (bars * BAR, 2)).astype(np.float32)
        (root / "audio").mkdir(exist_ok=True)
        sf.write(root / "audio/take.wav", noise, S, subtype="FLOAT")
        project.add_track(root, "take", "stem", "audio/take.wav", fx=fx, **track)
        return noise

    def stage(self, plugin, **params):
        return {"vst_path": str(plugin), "params": params}

    def print_of(self, root, tid, mode="in-process", start=0, frames=4 * BAR, timeline=None):
        track = project.load_song(root)["tracks"][tid]
        return daw._render_raw_track(root, track, BPM, BAR / S, frames, start, timeline or start + frames,
                                     vst_host_mode=mode, use_cache=False)

    # ---- what a plug-in must have heard --------------------------------

    def assert_told(self, right: np.ndarray, start: int, loop=None):
        """right: the plug-in's right channel from song sample start on. loop: (first, last) bar."""
        s = np.arange(start, start + len(right))
        ppq = s * BPM / (60 * S)
        want = np.select(
            [s % 8 == k for k in range(8)],
            [BPM / 1024, 3 / 64 + 4 / 4096, 0.5, s / 16777216, ppq / 4096, np.floor(ppq / 3) * 3 / 4096,
             (loop[0] * 3 / 4096 + 1 / 8192) if loop else 0, (loop[1] * 3 / 4096) if loop else 0],
        ).astype(np.float32)
        wrong = np.abs(right.astype(np.float64) - want) > 1e-9
        # The bar is the one at the start of the plug-in's block, at most 8192 samples earlier.
        earlier = (np.floor(np.maximum(start, s - 8191) * BPM / (60 * S) / 3) * 3 / 4096).astype(np.float32)
        wrong &= ~((s % 8 == 5) & (np.abs(right - earlier) <= 1e-9))
        if wrong.any():
            at = int(np.flatnonzero(wrong)[0])
            fields = ("tempo", "meter", "play state", "position", "quarter note", "bar", "loop start", "loop end")
            self.fail(f"{int(wrong.sum())} of {len(right)} samples were told wrong; first at song sample {start + at} "
                      f"(bar {(start + at) / BAR + 1:.3f}), {fields[(start + at) % 8]}: got {float(right[at])!r}, "
                      f"expected {float(want[at])!r}")

    def assert_same(self, got: np.ndarray, want: np.ndarray, start: int = 0):
        self.assertEqual(got.shape, want.shape)
        error = np.abs(got.astype(np.float64) - want)
        if error.max(initial=0) > 1e-7:
            at = int(np.argmax(error))
            self.fail(f"{int((error > 1e-7).sum())} samples differ; worst {error[at]:.4f} at song sample {start + at} "
                      f"(bar {(start + at) / BAR + 1:.3f})")

    # ---- tempo, position, loop -----------------------------------------

    def test_an_instrument_is_told_the_song_on_every_sample(self):
        for loop in (None, (1, 3)):
            root = self.song(loop)
            self.midi(root, self.synth)
            for mode in MODES:
                with self.subTest(loop=loop, mode=mode):
                    out = self.print_of(root, "lead", mode)
                    self.assert_told(out[:, 1], 0, loop)
                    # Nothing sounds before the first note: no warm-up note is left on.
                    self.assertEqual(float(np.abs(out[:3 * BEAT, 0]).max()), 0.0)
                    self.assertEqual(int(np.flatnonzero(out[:, 0])[0]), 3 * BEAT)

    def test_an_effect_is_told_the_song_from_a_later_bar(self):
        root = self.song()
        noise = self.audio(root, [self.stage(self.effect)])
        for mode in MODES:
            with self.subTest(mode=mode):
                out = self.print_of(root, "take", mode, start=2 * BAR, frames=BAR)
                self.assert_told(out[:, 1], 2 * BAR)
                self.assert_same(out[:, 0], noise[2 * BAR:3 * BAR, 0], 2 * BAR)

    def test_an_instrument_clip_is_told_where_it_sounds(self):
        root = self.song()
        self.midi(root, self.synth, beats=(0.0,),
                  clips=[{"start_bar": 0, "trim_end_s": 2.0}, {"start_bar": 2.5, "trim_end_s": 2.0}])
        out = self.print_of(root, "lead")
        self.assert_told(out[:BAR, 1], 0)
        self.assert_told(out[240000:240000 + BAR, 1], 240000)
        self.assertEqual(np.flatnonzero(np.diff((out[:, 0] != 0).astype(int)) == 1).tolist(), [240000 - 1])

    def test_returns_and_the_master_are_told_the_song(self):
        for where in ("return", "master"):
            with self.subTest(where=where):
                root = self.song()
                self.audio(root, [])
                data = project.load_song(root)
                if where == "return":
                    data["returns"] = {"echo": {"chain": [self.stage(self.effect)], "gain_db": 0.0}}
                    data["tracks"]["take"]["sends"] = {"echo": 0.0}
                    data["returns"]["echo"]["plugin_print"] = 2
                else:
                    data["master"].update(fx=[self.stage(self.effect)], plugin_print=2)
                project.save_song(root, data)
                out = daw.render_song(root, tag="told", use_cache=False, encode_flac=False, measure_loudness=False,
                                      start_bar=2)
                path = Path(out["master_wav"]) if where == "master" else Path(out["master_wav"]).parent / "returns/echo.wav"
                right = sf.read(path, always_2d=True)[0][:, 1]
                first = (-2 * BAR) % 8
                np.testing.assert_allclose(right[first::8], BPM / 1024, atol=1e-6)
                np.testing.assert_allclose(right[first + 2::8], 0.5, atol=1e-6)
                np.testing.assert_allclose(right[first + 3::8], (2 * BAR + first + 3 + 8 * np.arange(len(right[first + 3::8]))) / 16777216,
                                           atol=1e-6)

    def test_a_kept_return_print_is_not_reused_for_the_other_way_of_printing(self):
        root = self.song()
        self.audio(root, [])
        data = project.load_song(root)
        data["returns"] = {"echo": {"chain": [self.stage(self.effect)], "gain_db": 0.0}}
        data["tracks"]["take"]["sends"] = {"echo": 0.0}
        data["master"]["mix"] = "core"
        first = (-2 * BAR) % 8
        for way in (1, 2, 1):
            with self.subTest(way=way):
                data["returns"]["echo"]["plugin_print"] = way
                project.save_song(root, data)
                out = daw.render_song(root, tag="kept", encode_flac=False, measure_loudness=False)
                right = sf.read(Path(out["master_wav"]).parent / "returns/echo.wav", always_2d=True)[0][2 * BAR:, 1]
                told = bool(np.allclose(right[first::8], BPM / 1024, atol=1e-6))
                self.assertEqual(told, way == 2, "the return was printed the other way")

    # ---- delay ----------------------------------------------------------

    def test_an_instruments_delay_is_removed(self):
        root = self.song()
        self.midi(root, self.synth, params={"latency_samples": 480})
        for mode in MODES:
            with self.subTest(mode=mode):
                out = self.print_of(root, "lead", mode)
                self.assertEqual(int(np.flatnonzero(out[:, 0])[0]), 3 * BEAT)
                self.assert_told(out[:, 1], 0)

    def test_an_automated_effects_delay_leaves_no_hole_and_no_shift(self):
        root = self.song()
        noise = self.audio(root, [self.stage(self.effect, latency_samples=480)],
                           automation={"fx": [{"stage": 0, "param": "latency_samples", "points": [[0, 480], [4, 480]]}]})
        for mode in MODES:
            with self.subTest(mode=mode):
                out = self.print_of(root, "take", mode)
                self.assert_same(out[:, 0], noise[:, 0])
                self.assert_told(out[:, 1], 0)

    def test_a_delay_that_a_control_changes_leaves_no_hole_and_no_shift(self):
        root = self.song()
        points = [[0, 100], [1.0, 100], [1.0001, 480], [2.0, 480], [2.0001, 40], [4, 40]]
        noise = self.audio(root, [self.stage(self.effect)],
                           automation={"fx": [{"stage": 0, "param": "latency_samples", "points": points}]})
        for mode in MODES:
            with self.subTest(mode=mode):
                out = self.print_of(root, "take", mode)
                self.assert_same(out[:, 0], noise[:, 0])
                self.assert_told(out[:, 1], 0)

    # ---- saved sounds ---------------------------------------------------

    def patch_of(self, level: float) -> bytes:
        """The late synth's sound with a hidden level, as its own window would save it."""
        class_id, chunks = plugin_paths.parse_vstpreset(plugin_host.load_plugin(self.late).preset_data)
        return plugin_host._preset(class_id, chunks[b"Comp"][:-8] + np.float64(level).tobytes(), b"")

    def test_a_captured_preset_is_the_one_saved_and_printed(self):
        root = self.song()
        self.midi(root, self.late)
        preset = self.folder / "quiet.vstpreset"
        preset.write_bytes(self.patch_of(0.25))
        vst_host.capture_sound(root, "lead", preset=preset)
        state = project.load_song(root)["tracks"]["lead"]["engine"]["state"]
        saved = plugin_paths.parse_vstpreset(plugin_paths.state_bytes({"state": state}))[1][b"Comp"]
        self.assertEqual(float(np.frombuffer(saved[-8:])[0]), 0.25, "the saved sound is not the loaded preset")
        for mode in MODES:
            with self.subTest(mode=mode):
                self.assertAlmostEqual(float(self.print_of(root, "lead", mode)[3 * BEAT + 100, 0]), 0.025, places=6)

    def test_a_saved_sound_is_printed_by_a_plugin_that_takes_it_over_while_processing(self):
        root = self.song()
        self.midi(root, self.late, state=plugin_paths.make_state(self.patch_of(0.25)))
        for mode in MODES:
            with self.subTest(mode=mode):
                self.assertAlmostEqual(float(self.print_of(root, "lead", mode)[3 * BEAT + 100, 0]), 0.025, places=6)

    # ---- knobs, buses ----------------------------------------------------

    def test_a_knob_the_maker_renamed_is_still_set(self):
        folder = Path(tempfile.mkdtemp(dir=self.folder))
        plugin = build(folder, "PawTestKnob")
        renamed = build(folder / "later", "PawTestKnob", "-DPAWTEST_RENAMED")
        root = self.song()
        self.midi(root, plugin, params={"gain_db": -6.0},
                  automation=None)
        before = float(self.print_of(root, "lead")[3 * BEAT + 100, 0])
        self.assertAlmostEqual(before, 0.1 * 10 ** (-6.0 / 20), places=3)
        shutil.copyfile(binary_of(renamed), binary_of(plugin))
        with vst_host.collect_notes() as notes:
            after = float(self.print_of(root, "lead")[3 * BEAT + 100, 0])
        self.assertEqual(after, before, notes)
        self.assertEqual(notes, [])

    def test_extra_outputs_and_a_sidechain_input_are_reported(self):
        root = self.song()
        self.audio(root, [self.stage(self.buses)])
        out = daw.render_song(root, tag="buses", use_cache=False, encode_flac=False, measure_loudness=False)
        said = " ".join(out["warnings"])
        self.assertIn("2 audio outputs", said)
        self.assertIn("sidechain input", said)

    # ---- which way a channel prints -------------------------------------

    def test_an_existing_track_keeps_the_old_way_until_it_is_switched(self):
        import plugin_print

        root = self.song()
        self.midi(root, self.synth)
        self.assertEqual(project.load_song(root)["tracks"]["lead"]["plugin_print"], 2)
        data = project.load_song(root)
        del data["tracks"]["lead"]["plugin_print"]  # as a song saved before
        project.save_song(root, data)
        project.update_track(root, "lead", gain_db=-1.0, fx=[self.stage(self.effect)])
        self.assertNotIn("plugin_print", project.load_song(root)["tracks"]["lead"])
        self.assertEqual(plugin_print.status(project.load_song(root)), {"lead": 1})
        right = self.print_of(root, "lead")[:, 1]
        self.assertEqual(float(right[96000]), 120 / 1024)  # told 120 bpm whatever the song's tempo
        self.assertEqual(float(right[2]), 0.25)  # and that it is not playing
        plugin_print.switch(root, "lead", 2)
        self.assert_told(self.print_of(root, "lead")[:, 1], 0)
        plugin_print.switch(root, "lead", 1)
        self.assertEqual(float(self.print_of(root, "lead")[2, 1]), 0.25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
