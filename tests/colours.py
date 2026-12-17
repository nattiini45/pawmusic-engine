import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
from palette import bloom, dynamics, palette, tape

parts = palette(
    5,
    100,
    [(0.1, 43, 0.43, True, 0.08), (0.76, 44, 0.26, False, 0.06)],
    [(0.1, "kick", 0.4, 0), (0.7, "snare", 0.2, 0.1), (0.2, "hat", 0.1, 0.3)],
    [(0.2, 45, 0.4, False)],
    [(0.3, 69, 0.35)],
    [(0.1, 65, 0)],
)
parts["bloom"] = bloom(parts["fm"] * 0.2)
parts["tape"] = tape(parts["fm"], [0.25], 100)
assert np.max(abs(parts["tape"] - tape(parts["fm"], [], 100))) > 0.0001
mix = dynamics(parts)
for name, v in mix.items():
    assert (
        v.shape == (240000, 2) and np.isfinite(v).all() and np.max(abs(v)) > 0.0001
    ), name
print("PASS palette:", sorted(mix))
