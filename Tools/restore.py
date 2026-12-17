"""Pin a workstation runtime or restore it to a new directory. No project paths."""

import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from layout import ROOT, D, fx

lock = ROOT / "runtime.lock.json"
refs = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def files(home):
    for folder in (
        "LMMS",
        "sfizz",
        "Dragonfly",
        "Electric",
        "Piano",
        "Guitar",
        "VSCO-CE",
        "Copper/vendor/DPF/distrho",
        "Copper/vendor/DPF/utils",
        "Copper/air",
        "Copper/Licenses",
        "Copper/Copper.vst3",
        "Flint/Flint.vst3",
    ):
        base = home / folder
        if not base.is_dir():
            raise FileNotFoundError(base)
        for f in sorted(base.rglob("*")):
            if not f.is_file() or "projects" in f.relative_to(base).parts:
                continue
            if f.is_symlink() or not f.resolve().is_relative_to(base.resolve()):
                raise ValueError(f)
            if f.suffix.lower() in {
                ".mmp",
                ".mmpz",
                ".mid",
                ".midi",
                ".flac",
                ".mp3",
                ".bak",
                ".pyc",
            }:
                continue
            yield f.relative_to(home).as_posix()
    yield from (
        "Copper/vendor/DPF/LICENSE",
        "Copper/vendor/DPF/LICENSING.md",
        "Flint/Emilyguitar.txt",
        "Flint/DPF.txt",
        "Flint/Source/emily.zip",
    )


def verify(home, info):
    for k, h in info.items():
        if digest(home / k) != h:
            raise ValueError("hash mismatch: " + k)
    print("runtime verified", len(info), "files")


def pack(home, dest):
    if lock.exists():
        raise FileExistsError("Refusing to replace existing lock")
    info = {p: digest(home / p) for p in files(home)}
    if (
        info["Flint/Source/emily.zip"] != refs["Emilyguitar"]["sha256"]
        or info["Copper/air/CabsProc.cpp"] != refs["Airwindows"]["sha256"]
    ):
        raise ValueError("source changed")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in info:
            z.write(home / p, p)
    data = dict(archive=digest(dest), files=info)
    with lock.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    print(len(info), dest.stat().st_size, data["archive"])


def restore(bundle, home, data):
    if home.exists():
        raise FileExistsError(home)
    if digest(bundle) != data["archive"]:
        raise ValueError("archive mismatch")
    home.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=home.parent) as temp:
        stage = Path(temp) / "runtime"
        stage.mkdir()
        with zipfile.ZipFile(bundle) as z:
            if sorted(z.namelist()) != sorted(data["files"]):
                raise ValueError("unexpected member")
            for name in data["files"]:
                p = stage / name
                if not p.resolve().is_relative_to(stage.resolve()) or ":" in name:
                    raise ValueError(name)
                p.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as a, p.open("xb") as b:
                    shutil.copyfileobj(a, b)
        verify(stage, data["files"])
        stage.rename(home)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "pack":
        pack(*map(Path, args))
    elif cmd == "restore":
        restore(Path(args[0]), D, json.loads(lock.read_text(encoding="utf-8")))
    elif cmd == "check":
        verify(D, json.loads(lock.read_text(encoding="utf-8"))["files"])
        if digest(fx) != refs["Supermassive"]["sha256"]:
            raise ValueError("Check Supermassive version")
        print("Supermassive verified")
    else:
        raise SystemExit("pack ROOT ZIP | restore ZIP | check")
