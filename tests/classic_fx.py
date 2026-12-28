"""The built-in effects older songs name (Tools/classic_fx.py) keep the sound those songs were made with.

The expected numbers are what Pedalboard 0.9.26 gave for the same signal and settings: sixteen samples
spread over both channels, then the level of the whole. Pedalboard is blocked from importing here.
MP3 compression and pitch shifting come from the installed FFmpeg; those tests are skipped where it has
no libmp3lame or rubberband.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
sys.modules["pedalboard"] = None  # any import of it now fails

import classic_fx

S = 48000
CASES = [
    ("Gain", {"gain_db": -7.5}),
    ("Clipping", {"threshold_db": -12}),
    ("Distortion", {"drive_db": 18}),
    ("Invert", {}),
    ("Bitcrush", {"bit_depth": 5}),
    ("HighpassFilter", {"cutoff_frequency_hz": 600}),
    ("LowpassFilter", {"cutoff_frequency_hz": 1800}),
    ("PeakFilter", {"cutoff_frequency_hz": 900, "gain_db": 6, "q": 1.4}),
    ("LowShelfFilter", {"cutoff_frequency_hz": 300, "gain_db": -5, "q": 0.7}),
    ("HighShelfFilter", {"cutoff_frequency_hz": 5000, "gain_db": 4, "q": 0.9}),
    ("Compressor", {"threshold_db": -24, "ratio": 4, "attack_ms": 3, "release_ms": 60}),
    ("Limiter", {"threshold_db": -9, "release_ms": 40}),
    ("NoiseGate", {"threshold_db": -20, "ratio": 4, "attack_ms": 200, "release_ms": 30}),
    ("Delay", {"delay_seconds": 0.021, "feedback": 0.5, "mix": 0.4}),
    ("Chorus", {"rate_hz": 3, "depth": 0.6, "centre_delay_ms": 150, "feedback": 0.3, "mix": 0.5}),
    ("Phaser", {"rate_hz": -2, "depth": 0.8, "centre_frequency_hz": 900, "feedback": 0.4, "mix": 1.5}),
    ("Reverb", {"room_size": 0.6, "damping": 0.3, "wet_level": 0.5, "dry_level": 0.5, "width": 0.8}),
    ("LadderFilter", {"cutoff_hz": 1200, "resonance": 0.4, "drive": 2}),
    ("BrickwallLimiter", {"ceiling_db": -9, "release_ms": 20, "lookahead_ms": 2}),
    ("BrickwallLimiter", {"ceiling_db": -9, "release_ms": 5, "lookahead_ms": 0.01}),
    ("BrickwallLimiter", {"ceiling_db": -9, "release_ms": 20, "lookahead_ms": 2, "true_peak": True}),
    ("Resample", {"target_sample_rate": 9000}),
    ("GSMFullRateCompressor", {}),
]
EXPECTED = {
    (0, "whole"): [-0.137916, 0.001053, 0.012235, 0.020122, -0.113916, 0.072858, 0.10741, -0.104848, -0.016112, -0.00201, 0.018361, -0.205309, -0.054562, -0.033689, 0.054933],
    (1, "whole"): [-0.251189, 0.002496, 0.029013, 0.047716, -0.251189, 0.172773, 0.251189, -0.248633, -0.038207, -0.004766, 0.04354, -0.251189, -0.129386, -0.079889, 0.096302],
    (2, "whole"): [-0.98898, 0.019824, 0.22646, 0.361861, -0.973002, 0.879235, 0.965632, -0.962215, -0.2945, -0.037837, 0.33269, -0.999126, -0.773005, -0.561199, 0.482563],
    (3, "whole"): [0.32705, -0.002496, -0.029013, -0.047716, 0.270137, -0.172773, -0.254708, 0.248633, 0.038207, 0.004766, -0.04354, 0.486865, 0.129386, 0.079889, 0.130268],
    (4, "whole"): [-0.3125, 0.0, 0.03125, 0.0625, -0.28125, 0.1875, 0.25, -0.25, -0.03125, -0.0, 0.03125, -0.5, -0.125, -0.09375, 0.130662],
    (5, "whole"): [-0.181645, 0.007155, -0.064249, 0.059938, -0.209428, 0.153795, 0.216087, -0.1889, -0.066396, 0.095224, -0.015635, -0.32983, -0.198404, -0.119012, 0.111279],
    (6, "whole"): [-0.15701, -0.007402, 0.060036, -0.00295, -0.056582, 0.027497, 0.056535, -0.101773, 0.029132, -0.096869, 0.057691, -0.216059, 0.066555, 0.066369, 0.076204],
    (7, "whole"): [-0.338763, 1.1e-05, 0.009379, 0.06464, -0.267223, 0.186778, 0.275974, -0.28853, -0.046606, 0.01424, 0.038002, -0.540631, -0.132842, -0.052109, 0.135597],
    (8, "whole"): [-0.261563, 0.003978, -0.015811, 0.054147, -0.237076, 0.166964, 0.242687, -0.238717, -0.049728, 0.039137, 0.014834, -0.425091, -0.164422, -0.0898, 0.118671],
    (9, "whole"): [-0.416036, 0.000458, 0.067445, 0.064471, -0.395532, 0.26396, 0.402769, -0.331691, -0.074078, 0.005123, 0.027123, -0.610892, -0.256792, -0.138839, 0.178154],
    (10, "whole"): [-0.100613, 0.002177, 0.011115, 0.032851, -0.102227, 0.08067, 0.222177, -0.080856, -0.032668, -0.001817, 0.028167, -0.168068, -0.057943, -0.055545, 0.046273],
    (10, "streamed"): [-0.100613, 0.002177, 0.011115, 0.032851, -0.102227, 0.08067, 0.222177, -0.080856, -0.032668, -0.001817, 0.028167, -0.168068, -0.057943, -0.055545, 0.046273],
    (11, "whole"): [-1.0, 0.010833, 0.125918, 0.207094, -1.0, 0.643291, 1.0, -1.0, -0.165821, -0.020683, 0.188968, -1.0, -0.487842, -0.241216, 0.363574],
    (12, "whole"): [-0.314948, 0.002496, 0.029013, 0.047716, -0.270137, 0.172773, 0.254708, -0.248633, -0.038207, -0.004766, 0.04354, -0.486865, -0.129386, -0.079889, 0.124834],
    (13, "whole"): [-0.188195, 0.059464, 0.049986, 0.044256, -0.169581, 0.294234, 0.11206, -0.153429, -0.054952, 0.043327, 0.019342, -0.283372, -0.12853, 0.027344, 0.090586],
    (13, "streamed"): [-0.188195, 0.059464, 0.049986, 0.044256, -0.169581, 0.294234, 0.11206, -0.153429, -0.054952, 0.043327, 0.019342, -0.283372, -0.12853, 0.027344, 0.090586],
    (14, "whole"): [-0.163525, 0.001248, 0.014506, 0.021606, -0.099814, 0.045997, 0.222621, -0.124317, -0.019103, -0.002383, 0.02611, -0.22479, -0.097579, -0.112571, 0.069246],
    (14, "streamed"): [-0.163525, 0.001248, 0.014506, 0.021606, -0.099814, 0.045997, 0.222621, -0.124317, -0.019103, -0.002383, 0.02611, -0.22479, -0.097579, -0.112571, 0.069246],
    (15, "whole"): [-0.00841, -0.015475, 0.095658, -0.051601, -0.289429, 0.088264, -0.151314, -0.14817, 0.012904, -0.02252, 0.026283, -0.067608, -0.079446, 0.034457, 0.130806],
    (16, "whole"): [-0.32705, 0.014026, -0.008113, 0.052707, -0.378132, 0.183555, 0.313073, -0.248633, -0.063551, -0.013923, 0.035629, -0.529834, -0.109144, -0.020355, 0.138641],
    (16, "streamed"): [-0.32705, 0.014026, -0.008113, 0.052707, -0.378132, 0.183555, 0.313073, -0.248633, -0.063551, -0.013923, 0.035629, -0.529834, -0.109144, -0.020355, 0.138641],
    (17, "whole"): [-0.138705, -0.015116, 0.092987, 0.029892, -0.029648, 0.020059, 0.06489, -0.174568, 0.026762, -0.064273, 0.06075, -0.182672, 0.04655, 0.067723, 0.065076],
    (18, "whole"): [-0.276945, 0.002387, 0.028649, 0.047545, -0.130319, 0.133482, 0.115363, -0.210542, -0.036531, -0.004706, 0.043384, -0.234872, -0.099962, -0.036184, 0.084898],
    (18, "streamed"): [-0.276945, 0.081929, 0.061409, -0.116806, -0.042711, -0.002178, 0.009495, -0.210542, -0.098909, 0.129716, -0.028575, 0.080766, -0.026733, 0.002372, 0.084898],
    (19, "whole"): [-0.288881, 0.002494, 0.029012, 0.047716, -0.165883, 0.169749, 0.176353, -0.219616, -0.038177, -0.004766, 0.04354, -0.298969, -0.127121, -0.055313, 0.090969],
    (19, "streamed"): [-0.288881, -0.005203, 0.015808, -0.037163, -0.151292, -0.13656, -0.084741, -0.219616, 0.040312, -0.005893, 0.106878, -0.024175, 0.202019, 0.072004, 0.090968],
    (20, "whole"): [-0.20484, 0.002219, 0.025416, 0.045977, -0.103382, 0.124901, 0.085616, -0.155726, -0.033969, -0.004175, 0.041953, -0.186324, -0.093535, -0.026853, 0.06996],
    (20, "streamed"): [-0.20484, 0.003254, -0.209408, -0.13078, -0.073966, -0.046388, 0.002113, -0.155726, -0.032957, -0.180626, -0.069056, 0.194003, -0.107063, 0.012274, 0.069971],
    (21, "whole"): [-0.131635, 0.000787, -0.001545, -0.002957, -0.123931, 0.060217, 0.163235, -0.049496, 0.045633, -0.047453, 0.059874, -0.207429, 0.080594, 0.112903, 0.083049],
    (22, "whole"): [-0.060459, 0.0064, -0.016602, 0.031916, -0.095744, 0.029351, 0.16458, -0.060459, 0.0064, -0.016602, 0.031916, -0.095744, 0.029351, 0.16458, 0.050764],
}


def signal() -> np.ndarray:
    rng = np.random.default_rng(3)
    level = np.repeat(10 ** rng.uniform(-1.6, 0, 24), 400)
    t = np.arange(9600) / S
    tone = 0.3 * np.sin(2 * np.pi * np.array([[110.0], [223.0]]) * t)
    return ((rng.uniform(-0.6, 0.6, (2, 9600)) + tone) * level).astype("f")


def heard(name: str, settings: dict, how: str) -> np.ndarray:
    effect, x = classic_fx.stage(name, settings), signal()
    if how == "whole":
        return effect(x, S)
    return np.concatenate([effect(x[:, i:i + 1600], S, reset=i == 0) for i in range(0, 9600, 1600)], axis=1)


class SoundsAsBefore(unittest.TestCase):
    def test_every_effect_that_was_rebuilt_is_checked(self):
        self.assertEqual({name for name, _ in CASES},
                         set(classic_fx.EFFECTS) - {"Mix"} - set(classic_fx.FFMPEG_EFFECTS))
        self.assertEqual({case for case, _ in EXPECTED}, set(range(len(CASES))))

    def test_samples(self):
        for (case, how), expected in EXPECTED.items():
            name, settings = CASES[case]
            with self.subTest(effect=name, how=how, **settings):
                audio = heard(name, settings, how)
                got = [*audio[:, 1199::1201].ravel(), np.sqrt(np.mean(audio.astype(float) ** 2))]
                np.testing.assert_allclose(got, expected, rtol=0, atol=1e-5)

    def test_a_long_gate_attack_lets_the_first_samples_through_as_before(self):
        audio = classic_fx.NoiseGate(attack_ms=1000)(signal(), S)
        np.testing.assert_allclose(audio[0, :4], [1.398419e-08, 1.609663e-06, -1.486487e-05, 0.002606424], rtol=1e-4)

    def test_lfo_and_feedback_effects_keep_the_samples_the_system_math_gave(self):
        # Another library's sine, exp or pow moves these samples by 1e-5 or more.
        for name, settings, channel, sample, expected in (
                ("Chorus", {"rate_hz": 0.7, "depth": 0.5, "centre_delay_ms": 48, "feedback": 0.9, "mix": 1.0},
                 0, 8269, 0.41840607),
                ("Phaser", {"rate_hz": 3.4, "depth": 1.0, "centre_frequency_hz": 1653, "feedback": 0.9, "mix": 1.0},
                 1, 8700, -1.2102664),
                ("LadderFilter", {"cutoff_hz": 1506, "resonance": 0.98, "drive": 2}, 0, 6775, -0.02678391)):
            with self.subTest(effect=name):
                audio = classic_fx.stage(name, settings)(signal(), S)
                self.assertAlmostEqual(float(audio[channel, sample]), expected, delta=5e-6)

    def test_the_phone_call_codec_hears_the_same_samples_as_before(self):
        # A last-digit difference in the resampler ahead of the codec sends it another way after 3.7 s here.
        t = np.arange(4 * S) / S
        triangle = lambda hz: 2 * np.abs(2 * ((t * hz) % 1) - 1) - 1
        left = (1 - (t * 4) % 1) * (0.5 * triangle(55) + 0.2 * triangle(220.5) + 0.1 * triangle(1330.25))
        audio = classic_fx.GSMFullRateCompressor()(np.stack([left, 0.75 * left]).astype("f"), S)
        np.testing.assert_allclose(
            [*audio[0, 178300::977][:14], level(audio[0])],
            [-0.004366, -0.028722, -0.27868, -0.282185, 0.121621, 0.048604, 0.322464, 0.039239, 0.110907, -0.127435,
             -0.070226, -0.076258, 0.022998, 0.00744, 0.145072], rtol=0, atol=1e-5)

    def test_levels_below_the_floor_do_what_they_did_before(self):
        for name, settings, expected in (
                ("LowShelfFilter", {"gain_db": -120}, [0.0, 0.0, 0.0]),
                ("HighShelfFilter", {"gain_db": -120}, [0.0, 0.0, 0.0]),
                ("Compressor", {"threshold_db": -150, "ratio": 4}, [-1.6917e-06, 4.7945e-07, -6.99086e-09]),
                ("Limiter", {"threshold_db": -120}, [-1.0, 0.47627, -0.00460705]),
                ("Limiter", {"threshold_db": -1000}, [1.0, 1.0, 1.0])):
            with self.subTest(effect=name, **settings):
                audio = classic_fx.stage(name, settings)(signal(), S)
                np.testing.assert_allclose(audio[0, [1199, 4800, 9001]], expected, rtol=1e-3, atol=1e-12)


class AutomatedResample(unittest.TestCase):
    """Automation runs Resample block by block. The old effect kept the first block's rate and put some
    silence after that block, which depends only on the rate. The samples are what Pedalboard 0.9.26 gave."""

    def render(self, rate: int) -> np.ndarray:
        import daw

        return daw._apply_fx(np.ascontiguousarray(signal().T), [{"fx": "Resample", "target_sample_rate": rate}],
                             [{"stage": 0, "param": "target_sample_rate", "points": [[0, rate]]}], bar_s=2.0)

    def test_it_keeps_the_old_samples(self):
        for rate, expected in (
                (8000, [-0.010934, -0.002805, -0.000757, 0.006455, 0.011618, -0.021305, -0.030575, 0.077948,
                        -0.057063, -0.032581, -0.001515, 0.027859, 0.035483, -0.018725, 0.081276]),
                (22050, [0.026375, -0.0294, -0.003467, 0.059265, -0.011342, -0.161903, -0.034382, 0.071509,
                         0.134709, 0.002461, 0.010897, 0.047831, -0.005159, 0.014474, 0.099503])):
            with self.subTest(rate=rate):
                out = self.render(rate)
                np.testing.assert_allclose([*out[1199::1201].ravel(), level(out)], expected, rtol=0, atol=1e-5)

    def lane(self, points: list, channels: int = 2, start_frame: int = 0) -> np.ndarray:
        import daw

        audio = np.ascontiguousarray(signal()[:channels].T)
        return daw._apply_fx(audio, [{"fx": "Resample", "target_sample_rate": 8000}],
                             [{"stage": 0, "param": "target_sample_rate", "points": points}], bar_s=2.0,
                             start_frame=start_frame)

    def test_a_moving_lane_keeps_the_old_samples(self):
        stereo = [-0.01144, -0.002359, -0.001056, 0.006356, 0.011024, -0.021653, -0.02947, 0.077627, -0.056254,
                  -0.035668, -0.001041, 0.027176, 0.036212, -0.019122, 0.081345]
        for points, channels, start_frame, expected in (
                ([[0, 8000], [1, 4000]], 2, 0, stereo),
                ([[0, 8000], [1, 4000]], 2, 12345,
                 [-0.017939, -0.001679, -0.004268, -0.005307, 0.011845, 0.00844, -0.036422, 0.046452, -0.106819,
                  -0.062808, 0.009554, 0.033497, 0.021647, -0.017785, 0.080493]),
                ([[0, 17213.7], [1, 4000]], 2, 0,
                 [0.17895, 0.040843, 0.011742, -0.011905, -0.052744, -0.079229, 0.005979, 0.049175, 0.100153,
                  -0.084685, 0.01609, 0.150458, -0.008645, 0.004822, 0.093401]),
                ([[0, 7900], [0.05, 30000], [0.08, 5000], [0.1, 96000]], 2, 0,
                 [-0.014385, -0.000175, 0.001255, 0.007292, 0.004364, -0.022582, -0.034817, 0.075234, -0.069516,
                  -0.019046, -0.001277, 0.02787, 0.029152, -0.01275, 0.081471]),
                ([[0, 5900], [0.05, 30000], [0.08, 5000], [0.1, 96000]], 2, 4000,
                 [0.268679, -0.109418, 0.012006, 0.05122, -0.1923, -0.173109, -0.005686, 0.053437, 0.007867,
                  0.032099, 0.11504, -0.038175, -0.005779, 0.000591, 0.103875]),
                ([[0, 5123.4], [0.1, 20000]], 1, 0,
                 [0.027863, -0.001185, -0.012961, 0.021043, 0.057632, -0.004443, -0.010533, 0.076009]),
                ([[0, 4400]], 1, 0,
                 [-0.0026, -0.017905, 0.005394, 0.04319, -0.012142, 0.005889, -0.002943, 0.073446]),
                ([[0, 4500]], 2, 0,
                 [-0.001272, 0.003281, -0.019211, -0.01102, -0.004578, 0.010809, 0.006436, -0.018371, 0.017339,
                  0.016392, 0.004753, 0.00576, -0.015716, -0.015977, 0.074898]),
                ([[0, 9000]], 2, 0,
                 [-0.010927, -0.04793, -0.016634, 0.009586, 0.02579, 0.003945, 0.012197, 0.020801, -0.088206,
                  -0.075395, 0.001213, -0.053663, 0.024693, -0.002327, 0.082938]),
                ([[0, 48000], [0.1, 12000]], 2, 0,
                 [0.305483, 0.075589, 0.001091, -0.027129, 0.002581, -0.011045, -0.071645, 0.031124, -0.083816,
                  0.070914, 0.060371, -0.097776, 0.003749, -0.004499, 0.127951])):
            with self.subTest(points=points, channels=channels, start_frame=start_frame):
                out = self.lane(points, channels, start_frame)
                np.testing.assert_allclose([*out[1199::1201].ravel(), level(out)], expected, rtol=0, atol=1e-5)

    def test_the_silence_is_the_one_measured_from_the_old_effect(self):
        for rate, silence in ((4000, 836), (4100, 819), (4499.75, 758), (4500, 748), (4500.25, 757), (6000, 576),
                              (7998.6665, 452), (11025, 347), (22050, 205), (32000, 161), (44100, 135),
                              (48000, 128), (48750, 127), (88200, 100), (96000, 96), (192000, 80)):
            with self.subTest(rate=rate):
                self.assertEqual(classic_fx._resample_gap(float(np.float32(rate))), silence)

    def test_no_rate_is_refused(self):
        for rate in (1, 100, 375, 1000, 3999.5, 4000, 4173.33, 191999.98, 192000.02, 200000, 240000, 1e6):
            with self.subTest(rate=rate):
                out = self.lane([[0, rate], [0.1, rate]], channels=1)
                self.assertEqual(out.shape, (9600, 1))
                self.assertTrue(np.isfinite(out).all())


class ShortChorusDelay(unittest.TestCase):
    """The old effect took a chorus delay below 1 ms as 1 ms. The samples are what Pedalboard 0.9.26 gave."""

    def test_a_delay_below_one_millisecond_sounds_as_one(self):
        import daw

        audio = np.ascontiguousarray(signal().T)
        chorus = {"fx": "Chorus", "rate_hz": 5, "depth": 0.6, "feedback": 0.5}
        one = [-0.117946, -0.027284, 0.119682, 0.042008, 0.004465, 0.14086, 0.136443, -0.101976, -0.024341,
               -0.01238, 0.035025, -0.268562, -0.022434, -0.020833, 0.091989]
        falling = [-0.117946, -0.027284, 0.119682, -0.035709, -0.042924, 0.132902, 0.135758, -0.101977,
                   -0.024341, -0.01238, 0.067017, -0.269762, -0.019215, -0.021377, 0.092044]
        for name, out, expected in (
                ("0 ms", daw._apply_fx(audio, [{**chorus, "centre_delay_ms": 0}]), one),
                ("0.5 ms", daw._apply_fx(audio, [{**chorus, "centre_delay_ms": 0.5}]), one),
                ("lane from 3 to 0 ms", daw._apply_fx(audio, [chorus], [{"stage": 0, "param": "centre_delay_ms",
                                                                         "points": [[0, 3], [0.1, 0]]}], 2.0), falling)):
            with self.subTest(name):
                np.testing.assert_allclose([*out.T[:, 1199::1201].ravel(), level(out)], expected, rtol=0, atol=1e-5)


class BuiltByTwoAtOnce(unittest.TestCase):
    """Two renders that both find the effects unbuilt. On Windows the second one's build cannot
    replace the file the first one has loaded, and both builds hold the same code."""

    def library(self, failure: OSError, first_build: bytes | None):
        with tempfile.TemporaryDirectory() as tmp, patch.object(classic_fx, "D", Path(tmp)), \
                patch.object(classic_fx.os, "replace", side_effect=failure):
            folder = Path(tmp) / "classic_fx" / classic_fx.source_hash()
            target = folder / ("classic_fx.dll" if classic_fx._WINDOWS else "classic_fx.so")

            def compile_(command, **_):
                Path(command[command.index("-o") + 1]).write_bytes(b"a fresh build")
                if first_build is not None:  # the other process puts its build in place meanwhile
                    target.write_bytes(first_build)
                return SimpleNamespace(returncode=0, stderr="")

            with patch.object(classic_fx.sp, "run", compile_):
                try:
                    path, error = classic_fx.library_path(), None
                except OSError as exc:
                    path, error = None, exc
            kept = target.read_bytes() if target.is_file() else None
            return path, target, kept, error, list(folder.glob("partial-*"))

    def test_a_build_already_in_place_stays(self):
        path, target, kept, error, partials = self.library(PermissionError("loaded"), b"the first build")
        self.assertIsNone(error)
        self.assertEqual(path, target)
        self.assertEqual(kept, b"the first build")
        self.assertEqual(partials, [])

    def test_with_no_build_in_place_the_error_stays(self):
        path, target, kept, error, partials = self.library(PermissionError("loaded"), None)
        self.assertIsInstance(error, PermissionError)
        self.assertIsNone(kept)
        self.assertEqual(partials, [])

    def test_any_other_error_stays(self):
        path, target, kept, error, partials = self.library(FileExistsError("not a loaded file"), b"the first build")
        self.assertIsInstance(error, FileExistsError)
        self.assertEqual(kept, b"the first build")
        self.assertEqual(partials, [])


def ffmpeg_has_both() -> bool:
    program = shutil.which("ffmpeg")
    return bool(program) and all(f" {part} " in classic_fx._ffmpeg_listing(program, listing) for listing, part, _ in
                                 (classic_fx.MP3Compressor.NEEDS, classic_fx.PitchShift.NEEDS))


def level(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio.astype(float) ** 2)))


def octaves(audio: np.ndarray) -> list[float]:
    """The level in dB of each octave from 100 Hz up."""
    power = (np.abs(np.fft.rfft(audio.astype(float) * np.hanning(audio.shape[1]), axis=1)) ** 2).sum(0)
    hz = np.fft.rfftfreq(audio.shape[1], 1 / S)
    edges = [100 * 2.0 ** i for i in range(8)] + [S / 2]
    return [float(10 * np.log10(power[(hz >= low) & (hz < high)].sum())) for low, high in zip(edges, edges[1:])]


class MadeByFfmpeg(unittest.TestCase):
    @unittest.skipUnless(ffmpeg_has_both(), "FFmpeg with libmp3lame and rubberband is not installed")
    def test_mp3_keeps_its_timing_and_samples(self):
        audio = classic_fx.MP3Compressor(vbr_quality=7)(signal(), S)
        self.assertEqual(audio.shape, (2, 9600))
        # LAME 3.100 (FFmpeg 8.1.1) is off by up to 0.0045 on three of these samples; LAME 3.101 matches.
        np.testing.assert_allclose(
            [*audio[:, 1199::1201].ravel(), level(audio)],
            [-0.253548, 0.016388, 0.051454, -0.052736, -0.256203, 0.052919, 0.185675, -0.064516, 0.005615,
             -0.006867, 0.058992, -0.353465, -0.013367, -0.102268, 0.11437], rtol=0, atol=4.5e-3)

    @unittest.skipUnless(ffmpeg_has_both(), "FFmpeg with libmp3lame and rubberband is not installed")
    def test_mp3_keeps_its_tone(self):
        np.testing.assert_allclose(octaves(classic_fx.MP3Compressor(vbr_quality=2)(signal(), S)),
                                   [48.0, 48.1, 40.1, 41.0, 44.6, 46.7, 50.4, 49.6], rtol=0, atol=0.5)

    @unittest.skipUnless(ffmpeg_has_both(), "FFmpeg with libmp3lame and rubberband is not installed")
    def test_pitch_shift_keeps_its_level_and_tone(self):
        for semitones, expected, whole in ((3, [47.0, 47.5, 36.7, 39.9, 41.7, 45.3, 47.9, 49.8], 0.10603),
                                           (-5, [47.2, 38.0, 39.4, 40.0, 43.8, 46.2, 49.5, 47.8], 0.1113)):
            with self.subTest(semitones=semitones):
                audio = classic_fx.PitchShift(semitones=semitones)(signal(), S)
                self.assertEqual(audio.shape, (2, 9600))
                np.testing.assert_allclose(octaves(audio), expected, rtol=0, atol=3)
                self.assertAlmostEqual(20 * np.log10(level(audio) / whole), 0, delta=1)

    @unittest.skipUnless(ffmpeg_has_both(), "FFmpeg with libmp3lame and rubberband is not installed")
    def test_a_shift_down_keeps_the_treble_the_old_one_kept(self):
        noise = np.random.default_rng(11).uniform(-0.5, 0.5, (2, 2 * S)).astype("f")
        audio = classic_fx.PitchShift(semitones=-12)(noise, S)[:, S // 2:S // 2 + S].astype(float)
        power = (np.abs(np.fft.rfft(audio, axis=1)) ** 2).sum(0)
        band = lambda low, high: 10 * np.log10(power[low:high].mean())
        np.testing.assert_allclose([band(low, high) - band(2000, 8000) for low, high in
                                    ((10000, 11000), (11000, 11700), (12000, 12700))], [-0.1, -2.4, -25.5], rtol=0, atol=4)

    def test_no_shift_leaves_the_signal_alone(self):
        with patch.object(classic_fx.child_process, "run_child", side_effect=AssertionError("ran a program")):
            np.testing.assert_array_equal(classic_fx.PitchShift()(signal(), S), signal())

    def test_block_automation_is_refused(self):
        for name in classic_fx.FFMPEG_EFFECTS:
            with self.subTest(effect=name), self.assertRaisesRegex(ValueError, "automation"):
                classic_fx.stage(name, {})(signal()[:, :64], S, reset=False)

    def test_a_missing_part_stops_and_is_named(self):
        for name, settings, part in (("MP3Compressor", {}, "libmp3lame"), ("PitchShift", {"semitones": 2}, "rubberband")):
            for found in ("/opt/ffmpeg", None):
                with self.subTest(effect=name, found=found), patch.object(classic_fx.shutil, "which", lambda _: found), \
                        patch.object(classic_fx, "_ffmpeg_listing", lambda *_: " V....D something else "):
                    with self.assertRaisesRegex(classic_fx.MissingFfmpeg, f"{name} needs FFmpeg with the '{part}'") as raised:
                        classic_fx.stage(name, settings)(signal(), S)
                    self.assertIn(classic_fx._FFMPEG_INSTALL, str(raised.exception))

    def test_a_song_without_these_effects_never_needs_ffmpeg(self):
        import daw
        import midi_ops
        import project

        found = shutil.which
        with tempfile.TemporaryDirectory() as tmp, patch.object(project, "current_branch", return_value="test"), \
                patch.object(project, "current_commit", return_value="test"):
            root = Path(tmp)
            midi_ops.write_midi(midi_ops.MidiDocument(960, 120, (4, 4), [midi_ops.Note(0, 1, 69, 100)], []),
                                root / "b.mid")
            song = project.default_song("plain", bars=1)
            song["master"].update(ceiling_db=-1.0, limiter="maximizer", tail_pad_s=0)
            song["tracks"].clear()
            song["tracks"]["p"] = dict(id="p", kind="midi", source="b.mid", engine=dict(type="synth"),
                                       fx=[dict(fx=name) for name in ("Reverb", "Compressor", "GSMFullRateCompressor")])
            song["returns"] = {"room": {"chain": "builtin:room", "gain_db": 0.0}}
            project.save_song(root, song)
            with patch.object(shutil, "which", lambda name, *a, **k: None if name == "ffmpeg" else found(name, *a, **k)), \
                    patch.object(classic_fx, "_ffmpeg_listing", side_effect=AssertionError("asked FFmpeg")):
                receipt = daw.render_song(root, encode_flac=False, measure_loudness=False)
            self.assertEqual(receipt.get("track_errors", {}), {})

    def test_only_the_chains_a_render_runs_need_ffmpeg(self):
        import daw
        import midi_ops
        import project

        mp3, plain = [dict(fx="MP3Compressor")], [dict(fx="Reverb")]
        with tempfile.TemporaryDirectory() as tmp, patch.object(project, "current_branch", return_value="test"), \
                patch.object(project, "current_commit", return_value="test"), \
                patch.object(classic_fx.shutil, "which", lambda _: None):
            root = Path(tmp)
            midi_ops.write_midi(midi_ops.MidiDocument(960, 120, (4, 4), [midi_ops.Note(0, 1, 69, 100)], []),
                                root / "b.mid")
            song = project.default_song("heard", bars=1)
            song["master"].update(ceiling_db=None, tail_pad_s=0, fx=mp3)
            track = dict(kind="midi", source="b.mid", engine=dict(type="synth"))
            song["tracks"] = {"p": dict(track, id="p", fx=plain, solo=True), "q": dict(track, id="q", fx=mp3)}
            song["returns"] = {"unsent": {"chain": mp3, "gain_db": 0.0}}

            def render(**options):
                project.save_song(root, song)
                return daw.render_song(root, encode_flac=False, measure_loudness=False, **options)

            self.assertEqual(sorted(render(tracks_only=True)["stems"]), ["p"])
            with self.assertRaises(classic_fx.MissingFfmpeg):
                render()
            song["master"]["fx"] = []
            render()
            song["tracks"]["p"]["sends"] = {"unsent": -6.0}
            with self.assertRaises(classic_fx.MissingFfmpeg):
                render()
            del song["tracks"]["p"]["sends"]
            if (ROOT / "Tools" / "core_host.py").is_file():
                song["tracks"]["p"]["fx"] = [dict(fx="paw:eq", id="eq-1")]
                song["master"]["sidechain"] = dict(key_track="q", tracks=["p"])
                with self.assertRaises(classic_fx.MissingFfmpeg):
                    render(tracks_only=True)

    @unittest.skipUnless(ffmpeg_has_both(), "FFmpeg with libmp3lame and rubberband is not installed")
    def test_a_song_render_stops_and_keeps_what_was_rendered(self):
        import daw
        import midi_ops
        import project

        with tempfile.TemporaryDirectory() as tmp, patch.object(project, "current_branch", return_value="test"), \
                patch.object(project, "current_commit", return_value="test"):
            root = Path(tmp)
            midi_ops.write_midi(midi_ops.MidiDocument(960, 120, (4, 4), [midi_ops.Note(0, 1, 69, 100)], []),
                                root / "b.mid")
            song = project.default_song("kept", bars=1)
            song["master"].update(ceiling_db=None, tail_pad_s=0)
            song["tracks"].clear()
            song["tracks"]["p"] = dict(id="p", kind="midi", source="b.mid", engine=dict(type="synth"),
                                       fx=[dict(fx="MP3Compressor")])
            project.save_song(root, song)
            daw.render_song(root, encode_flac=False, measure_loudness=False)
            before = {path: path.read_bytes() for path in (root / "renders").rglob("*") if path.is_file()}
            self.assertTrue(before)
            with patch.object(classic_fx, "_ffmpeg_listing", lambda *_: " V....D something else "), \
                    self.assertRaisesRegex(classic_fx.MissingFfmpeg, "MP3Compressor needs FFmpeg with the 'libmp3lame'"):
                daw.render_song(root, encode_flac=False, measure_loudness=False)
            after = {path: path.read_bytes() for path in (root / "renders").rglob("*") if path.is_file()}
            self.assertEqual(after, before)


class ShippedChains(unittest.TestCase):
    """Every chain PawMusic ships renders with Pedalboard blocked: the built-in ones and presets/chains."""

    def test_every_built_in_and_preset_chain_renders(self):
        import daw
        import perform

        presets = sorted(path.stem for path in (ROOT / "presets" / "chains").glob("*.json"))
        self.assertTrue(presets)
        time = np.arange(S) / S
        audio = np.stack([np.sin(2 * np.pi * 220 * time), np.sin(2 * np.pi * 331 * time)], axis=1)
        audio = np.ascontiguousarray(0.25 * audio, dtype=np.float32)
        audio[S // 2:] = 0
        for name in [*daw.BUILTIN_CHAINS, *presets]:
            with self.subTest(chain=name):
                stages = daw.BUILTIN_CHAINS.get(name) or perform.preset("chains", name)["stages"]
                for plugin in [stage["vst"] for stage in stages if "vst" in stage]:
                    try:
                        perform.named_plugin_path(plugin)
                    except StopIteration:
                        self.skipTest(f"{plugin} is not installed (setup.cmd installs it)")
                out = daw._apply_fx(audio.copy(), name)
                self.assertEqual(out.shape, audio.shape)
                self.assertTrue(np.isfinite(out).all())
                self.assertGreater(float(np.abs(out).max()), 0.01)
                self.assertGreater(float(np.abs(out - audio).max()), 0.01)


if __name__ == "__main__":
    unittest.main()
