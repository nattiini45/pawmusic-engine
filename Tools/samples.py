"""Sample sources that the instrument banks are built from, kept beside the main rack archive.

pack NAME DEST.zip      zip the set from the runtime and write locks/NAME.lock.json (refuses to replace either)
restore NAME SRC.zip    unpack a set into the runtime after checking the archive and every file; refuses existing folders
check NAME              verify the set in the runtime against its lock
list                    the sets and their folders

A set is a list of runtime folders. The lock pins the archive and each file, so a restored set rebuilds
the same banks (`Tools/instruments.py build NAME`). Licences travel inside the folders.
"""

import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from layout import ROOT, D
from restore import digest

SETS = {
    # Cedar (Meta Nylon Guitar), Walnut (FreePats Finger and Picked Bass YR), Willow (VSCO 2 CE flute, VCSL tenor recorder)
    "acoustic-v1": ["Guitar/Meta-Nylon-Guitar", "Bass/FreePats-ElectricBass-YR", "Willow/Source"],
}


def lock_of(name):
    return ROOT / "locks" / (name + ".lock.json")


def members(name):
    for folder in SETS[name]:
        base = D / folder
        if not base.is_dir():
            raise FileNotFoundError(base)
        for f in sorted(base.rglob("*")):
            if f.is_file():
                if f.is_symlink() or not f.resolve().is_relative_to(base.resolve()):
                    raise ValueError(f)
                yield f.relative_to(D).as_posix()


def verify(home, info):
    for k, h in info.items():
        if digest(home / k) != h:
            raise ValueError("hash mismatch: " + k)
    print("verified", len(info), "files")


def pack(name, dest):
    lock = lock_of(name)
    if lock.exists() or dest.exists():
        raise FileExistsError("Refusing to replace " + str(lock if lock.exists() else dest))
    info = {p: digest(D / p) for p in members(name)}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in info:
            z.write(D / p, p)
    lock.parent.mkdir(exist_ok=True)
    with lock.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(dict(archive=digest(dest), folders=SETS[name], files=info), f, indent=2, sort_keys=True)
        f.write("\n")
    print(name, len(info), "files", dest.stat().st_size, "bytes")


def restore(name, bundle):
    data = json.loads(lock_of(name).read_text(encoding="utf-8"))
    for folder in data["folders"]:
        if (D / folder).exists():
            raise FileExistsError(D / folder)
    if digest(bundle) != data["archive"]:
        raise ValueError("archive mismatch")
    with tempfile.TemporaryDirectory(dir=D) as temp:
        stage = Path(temp)
        with zipfile.ZipFile(bundle) as z:
            if sorted(z.namelist()) != sorted(data["files"]):
                raise ValueError("unexpected member")
            for item in data["files"]:
                p = stage / item
                if not p.resolve().is_relative_to(stage.resolve()) or ":" in item:
                    raise ValueError(item)
                p.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as a, p.open("xb") as b:
                    shutil.copyfileobj(a, b)
        verify(stage, data["files"])
        for folder in data["folders"]:
            (D / folder).parent.mkdir(parents=True, exist_ok=True)
            (stage / folder).rename(D / folder)
    print("restored", name)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "list":
        for k, v in SETS.items():
            print(k, v, "locked" if lock_of(k).is_file() else "no lock yet")
    elif cmd == "pack":
        pack(args[0], Path(args[1]))
    elif cmd == "restore":
        restore(args[0], Path(args[1]))
    elif cmd == "check":
        verify(D, json.loads(lock_of(args[0]).read_text(encoding="utf-8"))["files"])
    else:
        raise SystemExit(__doc__)
