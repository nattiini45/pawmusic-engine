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
plugin = Path(sys.argv[1])
if __name__ == "__main__":
    assert plugin.is_file(), "missing Flint VST3"
    p = load_plugin(str(plugin))
    print(p.name)
    assert p.is_instrument and p.name == "Flint"

    def note(bend=0, stops=0):
        p.stops = float(stops)
        return p(
            [
                mido.Message("note_on", note=72, velocity=125, time=0.05),
                mido.Message("pitchwheel", pitch=bend, time=0.18),
                mido.Message("note_off", note=72, time=0.68),
            ],
            duration=1.0,
            sample_rate=S,
            num_channels=2,
        )[0]

    a = note()
    z = note(8191)
    q = note(0, 1)
    freq = lambda m: np.argmax(abs(np.fft.rfft(m[n(0.27) : n(0.59)], S)))
    print("bend", freq(a), freq(z), "stop delta", db(q[n(0.68) :] - a[n(0.68) :]))
    assert (
        513 < freq(a) < 535
        and 574 < freq(z) < 602
        and db(q[n(0.68) :] - a[n(0.68) :]) > -80
    )
