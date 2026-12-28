import hashlib
import sys
from pathlib import Path

import mido
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
from plugin_host import load_plugin  # noqa: E402
V = Path.cwd()
S = 48000
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
n = lambda t: round(S * t)
db = lambda x: round(float(10 * np.log10(1.0e-14 + np.mean(x * x))), 3)
plug = Path(sys.argv[1])
assert plug.is_file(), "missing Copper instrument"
p = load_plugin(str(plug))
print(p.name, p.is_instrument, [k for k in p.parameters if not k.startswith("midi_")])
assert p.is_instrument
m = [
    mido.Message("note_on", note=58, velocity=106, time=0.03),
    mido.Message("note_off", note=58, time=0.83),
]
defaults = {k: float(getattr(p, k)) for k in ("drive", "wah", "space")}


def tone(**kw):
    q = p
    for k, v in (defaults | kw).items():
        setattr(q, k, v)
    a = q(m, duration=1.6, sample_rate=S, num_channels=2, buffer_size=256).T
    assert np.isfinite(a).all() and a.shape == (76800, 2)
    return a


a = tone()
print("level", db(a), abs(a).max(), db(a[S:]), db(a[:800]))
assert -50 < db(a) < -5 and db(a[:800]) < -100
for k in ["drive", "wah", "space"]:
    b = tone(**{k: 0.0})
    print(k, db(b - a))
    assert db(b - a) > -68
assert db(tone(space=0.0)[-8000:]) < -76
print("PASS")
