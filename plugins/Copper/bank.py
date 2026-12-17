import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
from layout import D

V = Path.cwd()
S = 48000
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
n = lambda t: round(S * t)
db = lambda x: round(float(10 * np.log10(1.0e-14 + np.mean(x * x))), 3)
# Build a self-contained DI bank for Copper, only integer sample data is embedded.
src = next((D / "Electric").rglob("*.sfz"))
(V / "Licenses").mkdir(exist_ok=True)
for i, j in [
    (src.parent / "LICENSE.txt", "FreePats.txt"),
    (D / "Copper/air/LICENSE", "Airwindows.txt"),
    (D / "Copper/vendor/DPF/LICENSE", "DPF.txt"),
]:
    shutil.copyfile(i, V / "Licenses" / j)
headers = []
pos = 0
manifest = []
with (V / "picks.bin").open("wb") as bank:
    for group in src.read_text(encoding="utf-8-sig").split("<group>")[1:]:
        m = re.search(r"(?:pitch_keycenter|\bkey)=(\d+)", group)
        assert m
        root = int(m[1])
        soft = int("hivel=" in group)
        for line in group.splitlines():
            if "sample=" not in line:
                continue
            f = src.parent / line.split("sample=")[-1].strip()
            a, s = sf.read(f, frames=4 * S, dtype="float32")
            assert a.ndim == 1 and s == S
            # Preserve the pick transient, scrub DC and subsonic noise, keep real ring-out, no loop.
            a = signal.sosfilt(
                signal.butter(2, 48, btype="high", fs=S, output="sos"), a
            )
            peak = np.max(abs(a[:S]))
            first = np.flatnonzero(abs(a) > 0.046 * peak)[0]
            a = a[max(0, first - 96) :][: int(3.55 * S)]
            a[:40] *= np.linspace(0, 1, 40)
            a[-4800:] *= np.linspace(1, 0, 4800) ** 2
            rms = np.std(a[850:11000])
            a *= min(0.103 / rms, 0.94 / max(abs(a)))
            raw = np.rint(a * 32767).astype("<i2")
            bank.write(raw.tobytes())
            headers.append("{%d,%d,%d,%d}" % (pos, len(a), root, soft))
            manifest.append([f.name, root, soft, len(a), int(first), sha(f)])
            pos += len(a)
print(
    "samples", len(headers), "frames", pos, sorted(set((a[1], a[2]) for a in manifest))
)
assert len(headers) >= 65
(V / "bank.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
src = D / "Copper/air/CabsProc.cpp"
assert sha(src) == "a53bb79267be426263c354b91ab9afee51ae7fcd7147006d120e1391ec91e16f"
# Numeric taps only: no downloaded code is executed. Airwindows Cabs, MIT.
air = src.read_text(encoding="utf-8", errors="replace")
taps = []
for which in (1, 2):
    block = air.split("case %d:" % which)[1].split("break;")[0]
    h = [1.0]
    for sign, num, value in re.findall(
        r"tempSampleL\s*([+-])=\s*\(bL\[(\d+)\]\s*\*\s*\(([\d.]+)", block
    ):
        assert int(num) == len(h)
        h.append(float(sign + value))
    assert len(h) > 65, len(h)
    h = np.array(h)
    h /= max(abs(np.fft.rfft(h, 4096)))
    taps.append(h)
    print(
        "cab",
        len(h),
        np.round(
            20
            * np.log10(
                abs(np.fft.rfft(h, 48000))[
                    [90, 150, 300, 500, 850, 1200, 1900, 3000, 4800, 7200]
                ]
            ),
            2,
        ),
    )
h = (
    np.pad(taps[0], (0, 128 - len(taps[0]))) * 0.68
    + np.pad(taps[1], (0, 128 - len(taps[1]))) * 0.32
)
(V / "bank.h").write_text(
    "static const Pick bank[]={"
    + ",".join(headers)
    + "};\nstatic const float cabinet[]={"
    + ",".join("%.9ef" % v for v in h)
    + "};\n",
    encoding="utf-8",
)
