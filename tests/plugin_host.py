"""PawMusic's own VST3 host (Tools/plugin_host.py), against test plug-ins built here.

The plug-ins are tests/pawtest_plugin.cpp: an instrument that adds a constant level per held note, so the
sample a note lands on is exact, and a pass-through effect. Both can delay and report it, keep a hidden
level in their state, and crash or hang on demand. tests/pawtest_quirks.cpp is built as an effect and an
instrument that behave as plug-ins from other makers do.

Pedalboard is blocked from importing here. The last tests compare, sample for sample, with what
Pedalboard 0.9.26 gave for the same plug-ins and input, kept here as SHA-256 digests.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess as sp
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mido
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
sys.modules["pedalboard"] = None  # any import of it now fails

import daw
import midi_ops
import perform
import plugin_host
import plugin_params
import plugin_paths
import project
import vst_host

S = 48000
# Digests of the samples (and of the parameter report) Pedalboard gave for the two scripts below.
PEDALBOARD = {
    "quirks": (
        "c1ecadae997a42b896e63c40cfadf1048a8ba75162c48a02f4d57abb9d3c2b2f",
        "4d3b94d64f42d16dbe06e21b8acdd3e91397152f7b6b7c80804f1a4321904ab1",
        "4d3b94d64f42d16dbe06e21b8acdd3e91397152f7b6b7c80804f1a4321904ab1",
        "4d3b94d64f42d16dbe06e21b8acdd3e91397152f7b6b7c80804f1a4321904ab1",
        "696e9d63836084fae88bfdbbd0bf27e308e588bbdcb859ab21a2ff570fc97c71",
        "6109d57e5019b7c7610f6941268aa6059e6be767a193a2296c072a3a3b46d79d",
        "8f93e6fd890e3184d1412396101a12bc2de89a79c26e32856d072814a8464cff",
        "8f93e6fd890e3184d1412396101a12bc2de89a79c26e32856d072814a8464cff",
        "8f93e6fd890e3184d1412396101a12bc2de89a79c26e32856d072814a8464cff",
        "8f568cdeaa688fe5724df18220cfb5beef4e59da3513ece93b9cf739d7ce5269",
    ),
    "same": (
        "2647aa0867bdc72617ce6db9113326305ff891f3178785993d21a11713b62e0d",
        "2f032227fb40f284fe2998dd88b16b6eaa0b5744dd19b82c737f8da9ab96a1a7",
        "2204c5d2f18545fbc32b45a5f0ffb11c71472dcbc29c1e7b968b7f3d03f83775",
        "ffecd33fa95fb4a73a2c8988f563f6c986b8722e5ae7ca96550d2b8d54898155",
        "323a0156396203444485d2dfb714b7dc7a2b1eb06b6d1a29dd3b78ee7b461b56",
        "ffecd33fa95fb4a73a2c8988f563f6c986b8722e5ae7ca96550d2b8d54898155",
        "4b355ecec8e46cf1ca5b77c3ed8d8abe016334787bc14451f0400aba482935ec",
    ),
}
PEDALBOARD_READ = "b02c8f2021dca150bfa00f83eba35348105027131960658a3107019f46fa2e86"


def build(folder: Path, name: str, *flags: str, source: str = "pawtest_plugin.cpp") -> Path:
    bundle = folder / (name + ".vst3")
    binary = bundle / "Contents" / plugin_paths._bundle_arch() / (name + (".vst3" if os.name == "nt" else ".so"))
    binary.parent.mkdir(parents=True)
    command = [*plugin_host._compiler(), "-std=c++17", "-O1", "-shared", "-fPIC", "-I",
               str(ROOT / "Tools/pawhost/vst3"), *flags, str(ROOT / "tests" / source),
               str(ROOT / "Tools/pawhost/vst3/pluginterfaces/base/coreiids.cpp"), "-o", str(binary)]
    done = sp.run(command, capture_output=True, text=True, timeout=900)
    if done.returncode:
        raise RuntimeError(done.stderr[-2000:])
    return bundle


def note(kind, key, seconds, velocity=127):
    return mido.Message("note_" + kind, note=key, velocity=velocity, time=seconds)


def gain_of(position: float) -> float:
    """The test plug-ins' gain at a normalized Gain position."""
    return 10 ** ((position * 24 - 12) / 20)


# "-6.0" is not a position the plug-in can parse, so the host takes the first one printing that text.
MINUS_6 = 0.248


def first_sound(audio: np.ndarray) -> int:
    return int(np.flatnonzero(np.abs(audio).max(axis=0))[0])


def impulses(audio: np.ndarray) -> list[tuple[int, float]]:
    return [(int(i), round(float(audio[0, i]), 4)) for i in np.flatnonzero(np.abs(audio[0]) > 1e-6)]


def quirk_plugins(folder: Path) -> tuple[Path, Path]:
    return (build(folder, "PawTestQuirks", source="pawtest_quirks.cpp"),
            build(folder, "PawTestQuirkSynth", "-DPAWTEST_INSTRUMENT", source="pawtest_quirks.cpp"))


class PluginHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name).resolve()
        cls.synth = build(cls.folder, "PawTestSynth")
        cls.effect = build(cls.folder, "PawTestFx", "-DPAWTEST_EFFECT")
        cls.trust = patch.dict(os.environ, {"PAWMUSIC_TRUSTED_PLUGIN_DIRS": json.dumps([str(cls.folder)])})
        cls.trust.start()

    @classmethod
    def tearDownClass(cls):
        cls.trust.stop()
        cls.tmp.cleanup()

    def play(self, plugin, messages, seconds=0.05, **kwargs):
        return plugin(messages, duration=seconds, sample_rate=S, buffer_size=64, **kwargs)

    def test_describes_the_plugin_and_its_parameters(self):
        p = plugin_host.load_plugin(self.synth)
        self.assertEqual((p.name, p.manufacturer_name, p.version), ("PawTestSynth", "PawMusic tests", "1.0.0"))
        self.assertTrue(p.is_instrument)
        self.assertFalse(plugin_host.load_plugin(self.effect).is_instrument)
        self.assertEqual(sorted(p.parameters), ["gain_db", "latency_samples", "mode"])
        self.assertEqual((p.gain_db, p.mode), (0.0, "Sine"))
        p.gain_db = -6.0
        p.mode = "Saw"
        self.assertEqual((p.gain_db, p.mode), (-6.0, "Saw"))
        with self.assertRaisesRegex(ValueError, "out of range"):
            p.gain_db = 40
        with self.assertRaisesRegex(ValueError, "not in list of valid values"):
            p.mode = "saw"
        with vst_host.collect_notes() as notes:
            vst_host.apply_params(p, {"gain": 1})
        self.assertIn("Did you mean: gain_db", notes[0])
        self.assertEqual(p.gain_db, -6.0)

    def test_notes_land_on_their_sample_at_their_velocity(self):
        p = plugin_host.load_plugin(self.synth)
        for reset in (True, False):
            audio = self.play(p, [note("on", 60, 1001.5 / S, 64), note("off", 60, 1500.5 / S)], reset=reset)
            self.assertEqual(audio.shape, (2, 2400))
            self.assertEqual(first_sound(audio), 1001)
            self.assertEqual(int(np.flatnonzero(audio[0])[-1]), 1499)
            self.assertAlmostEqual(float(audio[0, 1200]), 0.1 * 64 / 127, places=6)
            self.assertAlmostEqual(float(audio[1, 1200]), 0.05 * 64 / 127, places=6)

    def test_controllers_reach_their_mapped_parameter(self):
        p = plugin_host.load_plugin(self.synth)
        volume = mido.Message("control_change", control=7, value=0, time=0)
        audio = self.play(p, [volume, note("on", 60, 0)])
        self.assertAlmostEqual(float(audio[0, 100]), 0.1 * 10 ** (-12 / 20), places=6)

    def test_saved_sound_returns_in_a_fresh_instance(self):
        p = plugin_host.load_plugin(self.synth)
        p.gain_db = -6.0
        self.play(p, [])
        class_id, chunks = plugin_paths.parse_vstpreset(p.preset_data)
        gain, latency, mode, level = struct.unpack("<4d", chunks[b"Comp"])
        self.assertAlmostEqual(gain, MINUS_6)
        chunks[b"Comp"] = struct.pack("<4d", gain, latency, mode, 0.25)  # what only the state carries
        saved = plugin_host._preset(class_id, chunks[b"Comp"], b"")

        q = plugin_host.load_plugin(self.synth)
        q.preset_data = saved
        for _ in range(2):  # the reset before each render must keep it
            audio = self.play(q, [note("on", 60, 0)])
            self.assertAlmostEqual(float(audio[0, 100]), 0.25 * 0.1 * gain_of(MINUS_6), places=6)
        self.assertEqual(q.preset_data, saved)
        with self.assertRaises(ValueError):
            plugin_host.load_plugin(self.effect).preset_data = saved

    def test_capture_keeps_what_was_changed_in_the_window(self):
        def turn_a_knob(plugin):
            plugin.gain_db = -12.0

        out = self.folder / "captured.json"
        engine = plugin_paths.checked_engine({"type": "vst3", "path": str(self.synth), "params": {}})
        with patch.object(plugin_host.Plugin, "show_editor", turn_a_knob):
            vst_host._capture_child({"engine": engine, "editor": True, "output": str(out)})
        state = json.loads(out.read_text(encoding="utf-8"))
        _, chunks = plugin_paths.parse_vstpreset(plugin_paths.state_bytes({"state": state}))
        self.assertEqual(struct.unpack("<4d", chunks[b"Comp"])[0], 0.0)

    def test_effect_latency_is_compensated_and_instrument_latency_is_not(self):
        effect = plugin_host.load_plugin(self.effect)
        effect.latency_samples = 100
        x = np.zeros((2, 1000), "f")
        x[:, 10] = 0.5
        self.assertEqual(first_sound(effect(x, S)), 110)  # the plug-in only learns its latency by processing
        out = effect(x, S)
        self.assertEqual(effect.reported_latency_samples, 100)
        self.assertEqual(first_sound(out), 10)
        synth = plugin_host.load_plugin(self.synth)
        synth.latency_samples = 100
        self.assertEqual(first_sound(self.play(synth, [note("on", 60, 0.01)])), 580)

    def test_effect_keeps_layout_and_block_size_does_not_matter(self):
        effect = plugin_host.load_plugin(self.effect)
        x = np.random.default_rng(1).uniform(-0.5, 0.5, (2, 5000)).astype("f")
        whole = effect(x, S)
        np.testing.assert_array_equal(effect(x, S, buffer_size=64), whole)
        np.testing.assert_array_equal(effect.process(x, S, buffer_size=64, reset=True), whole)  # the plug-in kit's call
        np.testing.assert_array_equal(effect(x.T, S).T, whole)
        pieces = [effect(x[:, i:i + 64], S, reset=i == 0) for i in range(0, 5000, 64)]
        np.testing.assert_array_equal(np.concatenate(pieces, axis=1), whole)
        with self.assertRaisesRegex(ValueError, "stereo"):
            effect(x[:1], S)

    def test_a_crash_or_hang_ends_the_request_with_a_clear_message(self):
        fault = self.folder / "fault"
        with patch.dict(os.environ, {"PAWTEST_FAULT": str(fault), plugin_host.TIMEOUT_ENV: "5"}):
            for text, words in (("crash process", "PawTestSynth.*crashed the plug-in host while loading"),
                                ("hang process", "PawTestSynth.*did not answer within 5 s while loading")):
                with self.subTest(at="loading", fault=text):
                    fault.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(plugin_host.PluginHostError, words):
                        plugin_host.load_plugin(self.synth)
            for text, call, words in (
                    ("crash process", lambda p: self.play(p, []), "crashed the plug-in host while rendering"),
                    ("hang process", lambda p: self.play(p, []), "did not answer within 5 s while rendering"),
                    ("crash state", lambda p: p.preset_data, "crashed the plug-in host while saving its sound")):
                with self.subTest(at="after loading", fault=text):
                    fault.unlink(missing_ok=True)
                    plugin = plugin_host.load_plugin(self.synth)
                    fault.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(plugin_host.PluginHostError, words):
                        call(plugin)
            fault.unlink()
            self.assertEqual(self.play(plugin_host.load_plugin(self.synth), []).shape, (2, 2400))
        with self.assertRaisesRegex(ImportError, "Unable to load"):
            plugin_host.load_plugin(self.folder / "missing.vst3")
        junk = self.folder / "junk.vst3"
        junk.write_bytes(b"not a plug-in")
        with self.assertRaisesRegex(plugin_host.PluginLoadError, "Unable to load"):
            plugin_host.load_plugin(junk)

    def test_a_song_renders_without_pedalboard(self):
        song = self.folder / "Song"
        project.init_song(song, name="Host Song", bpm=120.0, key="C", bars=1)
        midi_ops.from_json({"bpm": 120, "notes": [{"beat": 1.0, "dur": 1.0, "pitch": 60, "vel": 127}]},
                           song / "midi/lead.mid")
        project.add_track(
            song, "lead", "midi", "midi/lead.mid",
            engine={"type": "vst3", "path": str(self.synth), "params": {"gain_db": -6.0}},
            fx=[{"vst_path": str(self.effect), "params": {"gain_db": -6.0}}],
        )
        data = project.load_song(song)
        data["master"].update(ceiling_db=None, tail_pad_s=0)
        project.save_song(song, data)
        for mode in ("in-process", "process"):
            with self.subTest(mode=mode):
                receipt = daw.render_song(song, tag=mode.replace("-", ""), use_cache=False, encode_flac=False,
                                          measure_loudness=False, vst_host_mode=mode)
                self.assertEqual(receipt.get("track_errors", {}), {})
                track = project.load_song(song)["tracks"]["lead"]
                stem = daw._render_raw_track(song, track, 120.0, 2.0, 96000, vst_host_mode=mode)
                self.assertEqual(first_sound(stem.T), 24000)
                self.assertAlmostEqual(float(stem[30000, 0]), 0.1 * gain_of(MINUS_6) ** 2, places=6)

    def test_building_the_host_uses_at_most_half_the_cores(self):
        count = """
import os, sys, time
time.sleep(1)
if hasattr(os, "sched_getaffinity"):
    cores = len(os.sched_getaffinity(0))
else:
    import ctypes
    allowed, machine = ctypes.c_size_t(), ctypes.c_size_t()
    ctypes.windll.kernel32.GetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.byref(allowed), ctypes.byref(machine))
    cores = bin(allowed.value).count("1")
sys.stderr.write(str(cores))
"""
        env = {key: value for key, value in os.environ.items() if key != plugin_host.CORES_ENV}
        with patch.dict(os.environ, env, clear=True):
            code, said = plugin_host._build([sys.executable, "-c", count], env)
            self.assertEqual(code, 0, said)
            self.assertLessEqual(int(said), max(1, os.cpu_count() // 2))
            with patch.dict(os.environ, {plugin_host.CORES_ENV: "1"}):
                self.assertEqual(plugin_host._build([sys.executable, "-c", count], env), (0, "1"))

    def test_a_host_build_that_another_process_loaded_stays(self):
        for first_build in (b"the first build", None):
            with self.subTest(first_build=first_build), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(plugin_host, "D", Path(tmp)), \
                    patch.object(plugin_host.os, "replace", side_effect=PermissionError("loaded")):
                folder = Path(tmp) / "pawhost" / plugin_host.source_hash()
                target = folder / ("pawhost.exe" if plugin_host._WINDOWS else "pawhost")

                def compiled(command, _env):
                    Path(command[command.index("-o") + 1]).write_bytes(b"a fresh build")
                    if first_build is not None:  # the other process puts its build in place meanwhile
                        target.write_bytes(first_build)
                    return 0, ""

                with patch.object(plugin_host, "_build", compiled):
                    if first_build is None:
                        with self.assertRaises(PermissionError):
                            plugin_host.host_binary()
                        self.assertFalse(target.exists())
                    else:
                        self.assertEqual(plugin_host.host_binary(), target)
                        self.assertEqual(target.read_bytes(), first_build)
                self.assertEqual(list(folder.glob("*.partial*")), [])

    def test_names_types_and_values_follow_the_texts(self):
        shown = {"ms": ["10ms", "20ms"], "khz": ["1kHz", "1.5khz"], "s": ["1 s", "2 s"], "onoff": ["Off", "On"],
                 "three": ["Off", "On", "Auto"]}
        params = plugin_params.build([(name, "") for name in shown],
                                     lambda i: [list(shown.values())[i][n > 500] if len(list(shown.values())[i]) == 2
                                                else list(shown.values())[i][n % 3] for n in range(1001)])
        kinds = {key: (p.type, p.label) for key, p in params.items() if key != "khz"}
        self.assertEqual(kinds, {"ms": (float, "ms"), "s": (str, None), "onoff": (bool, None), "three": (str, None)})
        self.assertEqual(params["khz"].valid_values, [1000.0, 1500.0])
        self.assertEqual(plugin_params.key_for("F# / C\u266f \u266d", ""), "f_sharp_c_sharp_flat")
        self.assertEqual(plugin_params.key_for("Ratio", ":1"), "ratio")
        self.assertEqual(plugin_params.key_for("Tail (ms)", "ms"), "tail_ms_ms")


class OtherMakers(unittest.TestCase):
    """What plug-ins from other makers do (tests/pawtest_quirks.cpp). The expected values are Pedalboard's."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.effect, cls.synth = quirk_plugins(Path(cls.tmp.name).resolve())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def hits(self, effect, **kwargs):
        x = np.zeros((2, 30000), "f")
        x[:, 10] = 1
        return impulses(effect(x, S, **kwargs))

    def strike(self, synth, **kwargs):
        return impulses(synth([note("on", 60, 0.01), note("off", 60, 0.02)], duration=1.0, sample_rate=S, **kwargs))

    def test_knobs_that_only_name_the_value_they_hold_can_be_set_by_name(self):
        p = plugin_host.load_plugin(self.effect)
        self.assertEqual(sorted(p.parameters), ["beat_s", "bypass", "delay_ms", "gain_db", "meter", "mix", "note",
                                                "program", "secret", "sync"])
        ranges = {key: (p.parameters[key].min_value, p.parameters[key].max_value) for key in ("mix", "delay_ms", "gain_db")}
        self.assertEqual(ranges, {"mix": (0.0, 100.0), "delay_ms": (0.0, 2000.0), "gain_db": (-12.0, 12.0)})
        self.assertEqual(p.parameters["sync"].valid_values, ["Msec", "Note"])
        self.assertEqual(p.parameters["note"].valid_values, ["1/4", "1/8", "1/16T"])
        vst_host.apply_params(p, {"mix": 80, "delay_ms": 125, "gain_db": -3})
        self.assertEqual((p.mix, p.delay_ms, p.gain_db), (80.0, 125.1, -3.0))
        self.assertEqual(self.hits(p), [(10, 0.1408), (6017, 0.5632)])

    def test_the_default_sound_is_the_one_songs_have(self):
        p = plugin_host.load_plugin(self.effect)
        # Naming the sync knob's values moves the delay from the plug-in's 250 ms to 500 ms, where it stays.
        self.assertEqual((p.mix, p.delay_ms, p.sync, p.note), (50.0, 500.0, "Msec", "1/4"))
        self.assertEqual(self.hits(p), [(10, 0.5), (24010, 0.5)])
        self.assertEqual(p.beat_s, 0.5)  # one beat at 120 bpm, which only the processor knows
        p.bypass = True
        self.assertEqual(self.hits(p), [(10, 1.0)])

    def test_a_loaded_sound_is_not_undone_by_what_was_set_at_load(self):
        p = plugin_host.load_plugin(self.effect)
        p.delay_ms = 125
        saved = p.preset_data
        q = plugin_host.load_plugin(self.effect)
        q.preset_data = saved
        self.assertEqual(q.delay_ms, 125.1)
        self.assertEqual(self.hits(q), [(10, 0.5), (6017, 0.5)])

    def test_an_instrument_keeps_them_through_the_reset_before_each_render(self):
        p = plugin_host.load_plugin(self.synth)
        for reset in (True, True, False):
            self.assertEqual(self.strike(p, reset=reset), [(480, 0.5), (24480, 0.5)])
        p.mix, p.delay_ms = 80, 125
        for _ in range(2):
            self.assertEqual(self.strike(p), [(480, 0.2), (6487, 0.8)])


class SameAsPedalboard(unittest.TestCase):
    """Old songs were rendered with Pedalboard: the same plug-in and input must give the same samples."""

    def heard(self, script, folder, *bundles):
        """(printed text, saved arrays) from PawMusic's host for the script."""
        target = folder / "heard.npz"
        done = sp.run([sys.executable, "-B", "-c", script, "plugin_host", str(ROOT / "Tools"), *map(str, bundles),
                       str(target)], check=True, stdout=sp.PIPE, text=True, timeout=600)
        with np.load(target) as saved:
            return done.stdout, [saved[key] for key in saved.files]

    def assert_as_pedalboard(self, name, takes):
        self.assertEqual(len(takes), len(PEDALBOARD[name]))
        for index, take in enumerate(takes):
            digest = hashlib.sha256(f"{take.dtype.str} {take.shape}".encode() + take.tobytes()).hexdigest()
            self.assertEqual(digest, PEDALBOARD[name][index], f"take {index} of '{name}' is not what Pedalboard gave")

    def test_same_names_values_and_samples_from_a_plugin_like_other_makers(self):
        script = r"""
import json, sys
import mido, numpy as np
sys.path.insert(0, sys.argv[2])
host = __import__(sys.argv[1])
heard, read = [], []
x = np.zeros((2, 30000), "f")
x[:, 10] = 1
notes = [mido.Message("note_on", note=60, velocity=127, time=0.01), mido.Message("note_off", note=60, time=0.02)]
def values(p):
    read.append({key: str(getattr(p, key)) for key in sorted(p.parameters)})
for path, play in ((sys.argv[3], lambda p: p(x, 48000)),
                   (sys.argv[4], lambda p: p(notes, duration=1.0, sample_rate=48000))):
    heard.append(play(host.load_plugin(path)))  # before anything has read its parameters
    p = host.load_plugin(path)
    read.append({key: [one.type.__name__, str(one.min_value), str(one.max_value), [str(v) for v in one.valid_values]]
                 for key, one in sorted(p.parameters.items())})
    values(p)
    p.mix, p.delay_ms, p.gain_db = 80, 125, -3
    heard += [play(p), play(p)]
    q = host.load_plugin(path)
    q.preset_data = p.preset_data
    values(q)
    heard.append(play(q))
    q.sync = "Note"
    heard.append(play(q))
    values(q)
np.savez(sys.argv[5], *heard)
print(json.dumps(read))
"""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            read, takes = self.heard(script, folder, *quirk_plugins(folder))
        report = json.dumps(json.loads(read), sort_keys=True)
        self.assertEqual(hashlib.sha256(report.encode()).hexdigest(), PEDALBOARD_READ)
        self.assertEqual(len(takes), 10)
        self.assert_as_pedalboard("quirks", takes)

    def test_same_samples(self):
        script = r"""
import json, sys
import mido, numpy as np
sys.path.insert(0, sys.argv[2])
host = __import__(sys.argv[1])
p = host.load_plugin(sys.argv[3])
notes = [mido.Message("note_on", note=60, velocity=90, time=0.0101), mido.Message("control_change", control=7, value=80, time=0.02),
         mido.Message("note_off", note=60, time=0.0403)]
p.gain_db = -3.0
p.latency_samples = 7
out = [p(notes, duration=0.05, sample_rate=48000, buffer_size=64), p(notes, duration=0.05, sample_rate=44100)]
f = host.load_plugin(sys.argv[4])
f.latency_samples = 33
x = np.random.default_rng(2).uniform(-0.5, 0.5, (2, 3000)).astype("f")
out += [f(x, 48000), f(x, 48000, buffer_size=64), f(x[:, :500], 48000, reset=False), f(x, 44100)]
q = host.load_plugin(sys.argv[3])  # a saved sound in a fresh instance
q.preset_data = p.preset_data
out += [q(notes, duration=0.05, sample_rate=48000, buffer_size=64)]
np.savez(sys.argv[5], *out)
"""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            synth = build(folder, "PawTestSynth")
            effect = build(folder, "PawTestFx", "-DPAWTEST_EFFECT")
            _, takes = self.heard(script, folder, synth, effect)
        self.assertEqual(len(takes), 7)
        self.assert_as_pedalboard("same", takes)


if __name__ == "__main__":
    unittest.main()
