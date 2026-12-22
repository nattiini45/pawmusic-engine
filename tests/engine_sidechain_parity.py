"""Bit-parity test for the sidechain envelope follower."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import daw


def scalar_reference(stems, sc_cfg):
    """The original per-sample follower, kept as the bit-exact reference."""
    key_id = sc_cfg.get("key_track")
    key = np.max(np.abs(stems[key_id]), axis=1).astype(np.float64)
    if float(np.max(key)) < 1e-8:
        return
    att_a = math.exp(-1.0 / max(1.0, float(sc_cfg.get("attack_ms", 5.0)) * 0.001 * daw.S))
    rel_a = math.exp(-1.0 / max(1.0, float(sc_cfg.get("release_ms", 120.0)) * 0.001 * daw.S))
    env = np.empty(len(key), dtype=np.float64)
    cur = 0.0
    for i, x in enumerate(key):
        a = att_a if x > cur else rel_a
        cur = a * cur + (1.0 - a) * x
        env[i] = cur
    norm_env = (env / max(1e-8, float(np.max(env)))).astype(np.float32)[:, None]
    for tid, amount in (sc_cfg.get("targets") or {}).items():
        if tid in stems:
            stems[tid] = stems[tid] * (1.0 - float(amount) * norm_env)


class SidechainParityTests(unittest.TestCase):
    def stems(self, seed, n):
        rng = np.random.default_rng(seed)
        key = (rng.standard_normal((n, 2)) * 0.4).astype(np.float32)
        key[100:400] = 0.0
        return {"k": key, "t": rng.standard_normal((n, 2)).astype(np.float32)}

    def test_follower_is_bit_identical(self):
        cases = [
            (0, 48000, {"key_track": "k", "targets": {"t": 0.7}, "attack_ms": 5.0, "release_ms": 120.0}),
            (1, 9000, {"key_track": "k", "targets": {"t": 1.0}, "attack_ms": 0.1, "release_ms": 3000.0}),
            (2, 200000, {"key_track": "k", "targets": {"t": 0.25}}),
        ]
        for seed, n, cfg in cases:
            with self.subTest(seed=seed):
                a, b = self.stems(seed, n), self.stems(seed, n)
                daw._apply_sidechain(a, cfg)
                scalar_reference(b, cfg)
                np.testing.assert_array_equal(a["t"], b["t"])


if __name__ == "__main__":
    unittest.main()
