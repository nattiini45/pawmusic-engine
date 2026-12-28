"""Independent scale, phrasing, bend and pressure checks for both Pipit generators."""

import sys
from pathlib import Path

import mido
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
from plugin_host import load_plugin  # noqa: E402

S = 48000
plugin = Path(sys.argv[1])
assert plugin.is_file(), "missing Pipit VST3"
from typing import Any
p: Any = load_plugin(str(plugin))
assert p.is_instrument and p.name == "Pipit", p.name
n = lambda t: round(t * S)
db = lambda x: float(10 * np.log10(1e-14 + np.mean(np.square(x))))
hz = lambda m: 440 * 2 ** ((m - 69) / 12)
BASE = dict(level=.7, air=.45, vibrato=0., glide=.3, attack=.15, release=.16, edge=.6, duct=0.)


def play(events, seconds, **params):
    for k, v in dict(BASE, **params).items():
        setattr(p, k, v)
    msgs = []
    for t, kind, a, b in sorted(events):
        if kind == "on":
            msgs.append(mido.Message("note_on", note=a, velocity=b, time=t))
        elif kind == "off":
            msgs.append(mido.Message("note_off", note=a, time=t))
        elif kind == "bend":
            msgs.append(mido.Message("pitchwheel", pitch=a, time=t))
        else:
            msgs.append(mido.Message("control_change", control=a, value=b, time=t))
    out = p(msgs, duration=seconds, sample_rate=S, num_channels=2, reset=True)
    assert np.isfinite(out).all() and abs(out).max() < 1.0, abs(out).max()
    return out[0]


def pitch(y, key):
    z = abs(np.fft.rfft(y*np.hanning(len(y)), 65536))
    cents = 1200*np.log2(z.argmax()*S/65536/hz(key))
    assert abs(cents) < 11, (key, cents)


scale = [60, 64, 67, 71, 74, 79, 84, 89, 93, 96]
data = []
for duct in (0., 1.):
    notes = [(i*.42+t, kind, key, 90) for i,key in enumerate(scale)
             for t,kind in [(0,'on'),(.36,'off')]]
    y = play(notes, 5., duct=duct)
    for i, key in enumerate(scale):
        part = y[n(i*.42+.11):n(i*.42+.33)]
        assert db(part)>-35
        pitch(part, key)
    assert db(y[-4800:]) < -90
    data.append(y)
    seq = [(0,'on',65,97), (.45,'on',69,86),(.52,'off',65,0),(.78,'bend',4096,0),
           (1.1,'cc',11,30),(1.5,'off',69,0)]
    a = play(seq, 2., duct=duct)
    b = play(seq[:2]+[(.36,'off',65,0)]+seq[3:], 2., duct=duct)
    pitch(a[n(.57):n(.76)],69)
    pitch(a[n(.86):n(1.09)],70)
    assert db(a[n(.42):n(.45)]) > db(b[n(.42):n(.45)])+8
    assert db(a[n(1.3):n(1.5)]) < db(a[n(.9):n(1.1)])-8
    print('duct', duct, 'scale, slur, bend, release, CC11 passed')
# Distinct dry spectra, not just a different gain.
def shape(y):
    v = abs(np.fft.rfft(y[:n(.35)]*np.hanning(n(.35))))
    return v / np.linalg.norm(v)
assert np.linalg.norm(shape(data[0])-shape(data[1])) > .09
print('Pipit probe passed')
