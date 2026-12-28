"""Maintainer only: prepare a new release from pinned local inputs. Never upload here.

package_studio.py NEW_DIRECTORY                 the four v1 ZIPs and a candidate lock
package_studio.py NEW_DIRECTORY --sound 3       rebuilt instruments only: studio-sound-3.zip from the probed
    --release studio-win64-v2 [NAME ...]        builds, and a candidate lock that adds it beside the first builds
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
import zipfile

from layout import D, ROOT, rebuilt_path, source_fingerprint
from restore import digest, refs
from sources import LOCKS, checked_path, verify_source
from studio_dist import TAG, PACKS, VOICES, MANIFEST, selections, voice_path, load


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


def probed(build, name):
    """The instrument `instruments.py build` last built and probed."""
    last = load(checked_path(build, name + ".latest"))
    if not re.fullmatch(name + r"(?:-\d+)?", last["folder"]):
        raise ValueError(name)
    return checked_path(build, last["folder"] + "/" + voice_path(name).split("/", 1)[1])


def take(path, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = path.read_bytes()
    if not raw.startswith(b"MZ"):
        raise ValueError(path)
    dest.write_bytes(raw)
    return digest(dest)


def inputs(folder, build, ixox, groups, pinned):
    for name in LOCKS:
        origin = ixox if name == "Ixox" else ROOT / "build/Sources" / name
        verify_source(name, origin, copy_to=folder / "Sources" / name)
    voices = {}
    for name in VOICES:
        member = voice_path(name)
        # Once instruments are rebuilt beside them, the first builds are what older songs play: the installed
        # pinned file is carried over, never a new build.
        path = checked_path(D, member) if pinned.get("rebuilt") else probed(build, name)
        voices[name] = groups["instruments"][member] = take(path, folder / member)
        if pinned.get("rebuilt") and voices[name] != pinned["voices"][name]:
            raise ValueError("Not the pinned first build: " + name)
    return voices


def rebuilt(dest, build, temporary, revision, release, names):
    """Pack the probed builds of names as the instruments of one sound revision."""
    files = {}
    for name in names:
        if load(checked_path(build, name + ".latest")).get("sources") != source_fingerprint(name):
            raise ValueError(f"{name}'s sources changed since its last build: run instruments.py build {name}")
        member = rebuilt_path(name, revision)
        files[member] = take(probed(build, name), temporary / member)
    archive = f"sound-{revision}"
    spec = dict(pack(dest / f"studio-{archive}.zip", files, temporary), tag=release)
    data = load(MANIFEST)
    data["archives"][archive] = spec
    data.setdefault("rebuilt", {})[str(revision)] = {name: files[rebuilt_path(name, revision)] for name in names}
    data.setdefault("built_from", {}).update({name: source_fingerprint(name) for name in names})
    print(archive, len(files), spec, flush=True)
    return data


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
    parser.add_argument("--sound", type=int, help="pack rebuilt instruments for this sound revision")
    parser.add_argument("--release", help="the release tag that will hold the --sound ZIP")
    parser.add_argument("names", nargs="*", help="with --sound: which instruments (default: all)")
    args = parser.parse_args()
    if bool(args.sound) != bool(args.release) or args.sound is not None and args.sound < 2:
        parser.error("--sound takes a revision from 2 and --release the tag for its ZIP")
    if set(args.names) - set(VOICES) or args.names and not args.sound:
        parser.error("names are instruments, given with --sound")
    dest = args.destination.resolve()
    dest.mkdir()
    pinned = load(MANIFEST)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp).resolve()
        if args.sound:
            data = rebuilt(dest, args.build.resolve(), folder, args.sound, args.release, args.names or list(VOICES))
        else:
            archives, groups = upstream(), selections()
            voices = inputs(folder, args.build.resolve(), args.ixox, groups, pinned)
            for name in PACKS:
                archives[name] = pack(dest / ("studio-" + name + "-v1.zip"), groups[name], folder)
                print(name, len(groups[name]), archives[name], flush=True)
            data = dict(pinned, tag=TAG, voices=voices)
            data["archives"] = {**pinned["archives"], **archives}
    (dest / "studio.lock.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
