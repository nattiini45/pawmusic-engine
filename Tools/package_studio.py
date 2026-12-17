"""Maintainer only: prepare a new release from pinned local inputs. Never upload here."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
import zipfile

from layout import D, ROOT
from restore import digest, refs
from sources import LOCKS, checked_path, verify_source
from studio_dist import TAG, PACKS, VOICES, selections, voice_path, load


def upstream():
    archives = {
        "LMMS": {"url": "https://github.com/LMMS/lmms/releases/download/v1.2.2/lmms-1.2.2-win64.exe",
                 "file": "lmms-1.2.2-win64.exe", "bytes": 36829951, "sha256": refs["LMMS"]["sha256"]},
        "DPF": {"url": "https://codeload.github.com/DISTRHO/DPF/zip/" + refs["DPF"]["commit"],
                "file": "DPF.zip", "bytes": 3610882,
                "sha256": "06ebc9c9a774d622167652f0b562d0f88a52eff846db4e5e6f3b5aaeb662c5c9"},
    }
    for key in ("sfizz", "Dragonfly"):
        archives[key] = dict(refs[key], file=refs[key]["url"].split("/")[-1])
    return archives


def inputs(folder, build, ixox, groups):
    for name in LOCKS:
        origin = ixox if name == "Ixox" else ROOT / "build/Sources" / name
        verify_source(name, origin, copy_to=folder / "Sources" / name)
    voices = {}
    for name in VOICES:
        last = load(checked_path(build, name + ".latest"))
        if not re.fullmatch(name + r"(?:-\d+)?", last["folder"]):
            raise ValueError(name)
        member = voice_path(name)
        path = checked_path(build, last["folder"] + "/" + member.split("/", 1)[1])
        dest = folder / member
        dest.parent.mkdir(parents=True, exist_ok=True)
        raw = path.read_bytes()
        if not raw.startswith(b"MZ"):
            raise ValueError(path)
        dest.write_bytes(raw)
        voices[name] = groups["instruments"][member] = digest(dest)
    return voices


def pack(path, files, temporary):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, sha in sorted(files.items()):
            root = temporary if name.startswith("Sources/") or name.endswith(".vst3") else D
            raw = checked_path(root, name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("Bad input: " + name)
            if re.search(rb"(?i)[a-z]:[\\/](users|projects)[\\/]", raw):
                raise ValueError("Machine path: " + name)
            z.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
    if path.stat().st_size >= 2**31:
        raise ValueError("Release asset too large")
    return dict(file=path.name, bytes=path.stat().st_size, sha256=digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--ixox", type=Path, default=ROOT / "build/Sources/Ixox")
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    dest = args.destination.resolve()
    dest.mkdir()
    archives, groups = upstream(), selections()
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp).resolve()
        voices = inputs(folder, args.build.resolve(), args.ixox, groups)
        for name in PACKS:
            archives[name] = pack(dest / ("studio-" + name + "-v1.zip"), groups[name], folder)
            print(name, len(groups[name]), archives[name], flush=True)
    data = dict(tag=TAG, archives=archives, voices=voices)
    (dest / "studio.lock.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
