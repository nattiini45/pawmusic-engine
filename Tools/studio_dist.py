"""Install or verify the pinned portable Windows studio. Never replace a working rack."""

import argparse
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess as sp
from child_process import run_child
import sys
import tempfile
import zipfile

from layout import ROOT, D, fx
from restore import digest, refs, lock
from sources import LOCKS, checked_path, stage, verify_source

REPO = "nattiini45/pawmusic"
TAG = "studio-win64-v1"
PACKS = ("banks", "acoustic", "sources", "instruments")
VOICES = ("Axle", "Breaker", "Cedar", "Copper", "Lark", "Maple", "Pipit", "Walnut", "Willow")
MANIFEST = ROOT / "studio.lock.json"
MARK = ".studio-distribution"
DPF = "Copper/vendor/DPF/"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selections():
    """Project only permitted inputs from the two legacy manifests, never walk a workstation."""
    base = load(lock)["files"]
    acoustic = load(ROOT / "locks/acoustic-v1.lock.json")["files"]
    groups = {}
    for component in ("LMMS", "sfizz", "Dragonfly"):
        groups[component] = {k: v for k, v in base.items() if k.startswith(component + "/") and k != "LMMS/Uninstall.exe"}
    groups["DPF"] = {k: v for k, v in base.items() if k.startswith(DPF)}
    for name, data, prefixes in [
        ("banks", base, ("Guitar/SpanishClassicalGuitar-", "Electric/EGuitarFSBS-direct ", "Piano/UprightPianoKW-", "VSCO-CE/")),
        ("acoustic", acoustic, ("Guitar/Meta-Nylon-Guitar/", "Bass/FreePats-ElectricBass-YR/", "Willow/Source/")),
    ]:
        groups[name] = {k: h for k, h in data.items() if k.startswith(prefixes)
                        and not any(part.startswith(".") for part in Path(k).parts)
                        and (Path(k).suffix.lower() in {".wav", ".flac", ".sfz"}
                             or Path(k).name.lower() in {"license", "cc0.txt", "license.txt", "readme.txt"}
                             or k == "Willow/Source/Recorder/provenance.json")}
    groups["sources"] = {}
    for name, file in LOCKS.items():
        for path, sha in load(file)["files"].items():
            target = path if name == "Ixox" else Path(path).name
            groups["sources"][f"Sources/{name}/{target}"] = sha
    groups["instruments"] = {k: base[k] for k in (
        "Copper/air/LICENSE", "Copper/air/CabsProc.cpp", "Copper/Licenses/FreePats.txt",
        "Copper/Licenses/DPF.txt", "Copper/Licenses/Airwindows.txt")}
    return groups


def voice_path(name):
    return f"{name}/{name}.vst3/Contents/x86_64-win/{name}.vst3"


def plan():
    data = load(MANIFEST)
    groups = selections()
    if data["tag"] != TAG or set(data["voices"]) != set(VOICES) or set(data["archives"]) != set(groups):
        raise ValueError("Wrong studio manifest")
    for key in ("LMMS", "sfizz", "Dragonfly"):
        if data["archives"][key]["sha256"] != refs[key]["sha256"]:
            raise ValueError("Upstream pin disagreement: " + key)
    for name, sha in data["voices"].items():
        groups["instruments"][voice_path(name)] = sha
    return data["archives"], groups


def verify_files(root, files):
    for name, sha in files.items():
        path = checked_path(root, name)
        if not path.is_file() or digest(path) != sha:
            raise ValueError("Missing or modified: " + name)


def validate(path, spec):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != spec["bytes"] or digest(path) != spec["sha256"]:
        raise ValueError(f"Invalid cache file: {path}. Move aside and retry; expected SHA-256 {spec['sha256']}")


def obtain(path, spec, *, offline):
    if path.exists() or path.is_symlink():
        validate(path, spec)
        return
    if offline:
        raise FileNotFoundError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / path.name
        if spec.get("url"):
            run_child(["curl.exe", "--proto", "=https", "--proto-redir", "=https", "-fsSL", "--retry", "2",
                    "--max-time", "600", "--output", partial, spec["url"]], check=True, timeout=1900)
        else:
            run_child(["gh", "release", "download", TAG, "--repo", REPO, "--pattern", path.name, "--dir", tmp],
                   check=True, timeout=1800)
        validate(partial, spec)
        if path.exists():
            raise FileExistsError(path)
        partial.rename(path)


def unpack(archive, root, files, group=None):
    """Release ZIPs have an exact member set. Vendor archives use only locked members."""
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(set(x.casefold() for x in names)) != len(names):
            raise ValueError("Duplicate ZIP member")
        if group is None and set(names) != set(files):
            raise ValueError("Unexpected or missing ZIP member")
        for target, sha in files.items():
            source = target
            if group == "DPF":
                source = "DPF-" + refs["DPF"]["commit"] + "/" + target.removeprefix(DPF)
            elif group:
                source = target.removeprefix(group + "/")
            info = z.getinfo(source)
            if stat.S_ISLNK(info.external_attr >> 16) or info.is_dir():
                raise ValueError(source)
            path = checked_path(root, target)
            path.parent.mkdir(exist_ok=True, parents=True)
            with z.open(info) as inp, path.open("xb") as out:
                if group == "DPF":
                    # The locked Windows checkout of the framework used core.autocrlf.
                    out.write(inp.read().replace(b"\n", b"\r\n"))
                else:
                    shutil.copyfileobj(inp, out)
            if digest(path) != sha:
                raise ValueError("Unexpected content: " + target)


def seven_zip():
    binary = shutil.which("7z.exe") or Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "7-Zip/7z.exe"
    if not Path(binary).is_file():
        raise FileNotFoundError("7-Zip required for LMMS extraction: https://www.7-zip.org/")
    return binary


def extract_lmms(archive, root, files):
    # Never run the NSIS installer. Ignore installer helpers, demos and uninstaller.
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        run_child([seven_zip(), "x", "-o" + tmp, archive], check=True, timeout=240, stdout=sp.DEVNULL)
        for name in files:
            src = checked_path(Path(tmp).resolve(), name.removeprefix("LMMS/"))
            dest = checked_path(root, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as inp, dest.open("xb") as out:
                shutil.copyfileobj(inp, out)
    verify_files(root, files)


def ensure_fresh(root):
    if checked_path(root, ".runtime").exists():
        raise FileExistsError("Existing .runtime: use check, or start in a fresh checkout")
    for name in LOCKS:
        dest = checked_path(root, "build/Sources/" + name)
        if dest.exists():
            verify_source(name, dest)


def check():
    if checked_path(ROOT, ".runtime") != D or checked_path(D, MARK).read_text(encoding="ascii") != TAG:
        raise ValueError("Not this checkout's portable rack. For legacy archives use Tools/restore.py check")
    _, groups = plan()
    for group, files in groups.items():
        verify_files(D, files)
        print(group, len(files), "verified")
    for name in LOCKS:
        verify_source(name, checked_path(ROOT, "build/Sources/" + name))


def install(cache, offline):
    if D != ROOT / ".runtime" or os.environ.get("PAWMUSIC_HOME"):
        raise ValueError("Unset PAWMUSIC_HOME before setup")
    if D.exists():
        check()
        return
    ensure_fresh(ROOT)
    seven_zip()
    archives, groups = plan()
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".studio-stage-") as tmp:
        pending = Path(tmp).resolve() / "runtime"
        pending.mkdir()
        for name, spec in archives.items():
            path = checked_path(cache, spec["file"])
            print("Acquiring", path.name, flush=True)
            obtain(path, spec, offline=offline)
            if name == "LMMS":
                extract_lmms(path, pending, groups[name])
            else:
                unpack(path, pending, groups[name], None if name in PACKS else name)
        for name in LOCKS:
            if not checked_path(ROOT, "build/Sources/" + name).exists():
                stage(name, pending / "Sources" / name)
        (pending / MARK).write_text(TAG, encoding="ascii")
        ensure_fresh(ROOT)
        pending.rename(D)
    check()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "install", "check", "prove"))
    parser.add_argument("--cache", type=Path, default=ROOT / "work/downloads")
    parser.add_argument("--offline", action="store_true", help="require all archives in cache")
    args = parser.parse_args()
    if args.action == "plan":
        archives, _ = plan()
        for spec in archives.values():
            print(spec["bytes"], spec["sha256"], spec.get("url") or f"https://github.com/{REPO}/releases/download/{TAG}/" + spec["file"])
        print("Total bytes:", sum(v["bytes"] for v in archives.values()))
        return
    if not __debug__ or sys.platform != "win32" or sys.maxsize < 2**32:
        raise SystemExit("Use Windows x64 and non-optimized Python")
    if args.action == "install":
        install(args.cache.resolve(), args.offline)
    else:
        check()
    if args.action in ("install", "prove"):
        from studio_proof import prove
        prove()
    print("Optional: Flint (Emilyguitar) and Valhalla Supermassive are not in the distribution. See STUDIO.md.")
    if fx.is_file():
        print("External Supermassive matches legacy version:", digest(fx) == refs["Supermassive"]["sha256"])


if __name__ == "__main__":
    main()
