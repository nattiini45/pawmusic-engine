import hashlib
import io
import json
import re
import shutil
import sys
import zipfile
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
z = zipfile.ZipFile(D / "Flint/Source/emily.zip")
assert (
    hashlib.sha256(Path(D / "Flint/Source/emily.zip").read_bytes()).hexdigest()
    == "ffef3b28972763820bee73660a25cf47ea6e13b184342fd5d325a5631598cacb"
)
V.mkdir(exist_ok=True)
(V / "Emilyguitar.txt").write_bytes(z.read("Emilyguitar/readme.txt"))
shutil.copyfile(D / "Copper/Licenses/DPF.txt", V / "DPF.txt")
manifest = []
head = []
pos = 0
with open("sg.bin", "wb") as bank:
    for group in z.read("Emilyguitar/emily_basic.sfz").decode().split("<group>")[1:]:
        m = re.search(r"pitch_keycenter=(\d+)", group)
        key = int(m[1]) if m else 60
        assert m or "c4_" in group
        if key >= 90:
            continue
        for path in re.findall(r"sample=(.+?\.wav)", group):
            path = path.replace(chr(92), "/")
            a, s = sf.read(io.BytesIO(z.read("Emilyguitar/" + path)))
            assert s == 44100 and a.ndim == 1
            layer = ["p", "mp", "mf", "f", "release"].index(path.split("_")[1])
            a = a[: s * 3]
            a = signal.sosfilt(
                signal.butter(2, 56, btype="high", fs=s, output="sos"), a
            )
            a[:10] *= np.linspace(0, 1, 10)
            w = min(len(a) // 4, 1850)
            a[-w:] *= np.linspace(1, 0, w) ** 2
            if layer < 4:
                a *= min(0.94 / max(abs(a)), 0.106 / max(0.05, a[1800:8000].std()))
            else:
                a *= min(1.6, 0.15 / max(abs(a)))
            assert abs(a).max() < 1
            bank.write(np.rint(a * 32767).astype("<i2").tobytes())
            head.append("{%d,%d,%d,%d}" % (pos, len(a), key, layer))
            pos += len(a)
            manifest.append([key, layer, len(a), path])
print(len(manifest), sorted(set(i[0] for i in manifest)), pos)
assert len(manifest) > 250
Path("sg.h").write_text(
    "static const Pick bank[]={" + ",".join(head) + "};", encoding="utf8"
)
(V / "sources.json").write_text(json.dumps(manifest), encoding="utf8")
