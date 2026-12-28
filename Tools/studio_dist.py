"""Install, update or verify the pinned portable Windows studio.

A working rack is never changed in place. An update builds the new set beside it, checks every pinned file,
swaps the two by rename and keeps the old one, so an interruption leaves one complete set or the other.
"""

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

from layout import ROOT, D, fx, MARK, rebuilt_path, source_fingerprint
from restore import digest, refs, lock
from sources import LOCKS, checked_path, stage, verify_source

REPO = "nattiini45/pawmusic"
TAG = "studio-win64-v1"
PACKS = ("banks", "acoustic", "sources", "instruments")
VOICES = ("Axle", "Breaker", "Cedar", "Copper", "Lark", "Maple", "Pipit", "Walnut", "Willow")
MANIFEST = ROOT / "studio.lock.json"
DPF = "Copper/vendor/DPF/"
# Beside .runtime: the set being built, the set it replaced, and the one on its way there during a swap.
NEXT, PREVIOUS, OUTGOING = ".runtime.next", ".runtime.previous", ".runtime.outgoing"
# Inside a hand-made rack: what is being added to it, until each folder is moved into place.
ADDING = ".studio-adding"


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


def own(group):
    """Our own release ZIPs hold exactly the locked files; a publisher's archive holds more."""
    return group in PACKS or group.startswith("sound-")


def plan():
    data = load(MANIFEST)
    groups = selections()
    for revision, voices in data.get("rebuilt", {}).items():
        if not set(voices) <= set(VOICES):
            raise ValueError("Wrong studio manifest")
        groups["sound-" + revision] = {rebuilt_path(name, int(revision)): sha for name, sha in voices.items()}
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
            run_child(["gh", "release", "download", spec.get("tag", TAG), "--repo", REPO, "--pattern", path.name, "--dir", tmp],
                   check=True, timeout=1800)
        validate(partial, spec)
        if path.exists():
            raise FileExistsError(path)
        partial.rename(path)


def unpack(archive, root, files, group=None, only=None):
    """Release ZIPs have an exact member set. Vendor archives use only locked members.
    only names the members to write, when the others are already in place."""
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(set(x.casefold() for x in names)) != len(names):
            raise ValueError("Duplicate ZIP member")
        if group is None and set(names) != set(files):
            raise ValueError("Unexpected or missing ZIP member")
        for target, sha in files.items():
            if only is not None and target not in only:
                continue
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


def fetch(root, cache, offline, wanted):
    """Write the wanted files into root. Only the archives that hold one of them are fetched."""
    archives, groups = plan()
    cache.mkdir(parents=True, exist_ok=True)
    for name, spec in archives.items():
        members = wanted.get(name)
        if not members:
            continue
        path = checked_path(cache, spec["file"])
        print("Acquiring", path.name, flush=True)
        obtain(path, spec, offline=offline)
        if name == "LMMS":
            extract_lmms(path, root, {member: groups[name][member] for member in members})
        else:
            unpack(path, root, groups[name], None if own(name) else name, only=set(members))


def outdated(root, files):
    """The locked files that root lacks or holds in another version."""
    return [name for name, sha in files.items()
            if not (path := checked_path(root, name)).is_file() or digest(path) != sha]


def stage_sources(home):
    """Put the installed build sources where the CLI reads them; an earlier version is moved aside."""
    for name in LOCKS:
        dest = checked_path(ROOT, "build/Sources/" + name)
        if dest.exists():
            try:
                verify_source(name, dest)
                continue
            except (OSError, ValueError):
                aside = next(path for i in range(1, 1000)
                             if not (path := dest.with_name(f"{name}.previous-{i}")).exists())
                dest.rename(aside)
                print("Kept the earlier", name, "sources in", aside, flush=True)
        stage(name, home / "Sources" / name)


def keep(source, target):
    """An unchanged file goes into the new set as a second name for the same data, so it costs no space."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def retire(root):
    previous = checked_path(root, PREVIOUS)
    if previous.exists():
        shutil.rmtree(previous)
    checked_path(root, OUTGOING).rename(previous)


def recover(root):
    """Finish or undo a swap that was cut off between its renames."""
    if not checked_path(root, OUTGOING).exists():
        return
    current, pending, outgoing = (checked_path(root, name) for name in (".runtime", NEXT, OUTGOING))
    if not current.exists():
        # The new set carries its mark only once every file in it has been checked.
        if not (pending / MARK).is_file():
            outgoing.rename(current)
            return
        pending.rename(current)
    retire(root)


def set_aside(root):
    """Move the rack out of the way of its replacement. Windows refuses while anything in it is open."""
    current, outgoing = checked_path(root, ".runtime"), checked_path(root, OUTGOING)
    try:
        current.rename(outgoing)
    except PermissionError as error:
        raise PermissionError("Close PawMusic Studio and anything else using .runtime, then run setup.cmd again. "
                              "Nothing was changed.") from error


def swap(root, incoming):
    """Make incoming the rack and the rack the previous one. A refused move leaves both where they were."""
    set_aside(root)
    try:
        checked_path(root, incoming).rename(checked_path(root, ".runtime"))
    except OSError:
        checked_path(root, OUTGOING).rename(checked_path(root, ".runtime"))
        raise
    retire(root)


def add_rebuilt(cache, offline):
    """A rack somebody put together by hand stays theirs: nothing in it is changed, moved or deleted. Only the
    rebuilt instruments are added, each as a new NAME/sound-N folder moved into place once every file is checked."""
    _, groups = plan()
    stage = checked_path(D, ADDING)
    if stage.exists():
        shutil.rmtree(stage)  # what an interrupted run left half built
    wanted, present, other = {}, [], []
    for group, files in groups.items():
        if not group.startswith("sound-"):
            continue
        for member, sha in files.items():
            folder = D / "/".join(member.split("/")[:2])
            if (D / member).is_file() and digest(D / member) == sha:
                present.append(folder)
            elif folder.exists():
                other.append(folder)
            else:
                wanted.setdefault(group, []).append(member)
    print("This rack in .runtime was put together by hand, so nothing in it is changed.", flush=True)
    if wanted:
        stage.mkdir()
        fetch(stage, cache, offline, wanted)
        for group, members in wanted.items():
            verify_files(stage, {member: groups[group][member] for member in members})
        for members in wanted.values():
            for member in members:
                folder = "/".join(member.split("/")[:2])
                (D / folder).parent.mkdir(exist_ok=True)
                (stage / folder).rename(D / folder)
                print("Added", folder, flush=True)
        shutil.rmtree(stage)
    if present:
        print("Already there:", ", ".join(path.relative_to(D).as_posix() for path in present))
    for path in other:
        print("Left as it is:", path.relative_to(D).as_posix(), "exists but is not the released file.",
              "Move it aside and run setup.cmd again to get that one.")
    print("Tracks of the newer sound play the rebuilt instruments; older songs play what they did before. "
          "The rest of this rack is your own: setup does not check or update it.")


def update(cache, offline):
    """Bring an installed rack up to the lock."""
    mark = checked_path(D, MARK)
    if not mark.is_file() or not mark.read_text(encoding="ascii").startswith("studio-win64-"):
        raise ValueError("Not this checkout's portable rack. For legacy archives use Tools/restore.py check")
    _, groups = plan()
    wanted = {name: stale for name, files in groups.items() if (stale := outdated(D, files))}
    if wanted:
        if "LMMS" in wanted:
            seven_zip()
        pending = checked_path(ROOT, NEXT)
        if pending.exists():
            shutil.rmtree(pending)  # what an interrupted update left half built
        replaced = {D / name for members in wanted.values() for name in members} | {D / MARK}
        print("Updating", sum(len(members) for members in wanted.values()), "files beside the installed rack", flush=True)
        shutil.copytree(D, pending, copy_function=keep,
                        ignore=lambda folder, names: [name for name in names if Path(folder) / name in replaced])
        fetch(pending, cache, offline, wanted)
        for files in groups.values():
            verify_files(pending, files)
        (pending / MARK).write_text(TAG, encoding="ascii")
        swap(ROOT, NEXT)
        print("Updated. The set it replaced is in", PREVIOUS, flush=True)
    elif mark.read_text(encoding="ascii") != TAG:
        partial = checked_path(D, MARK + ".partial")
        partial.write_text(TAG, encoding="ascii")
        os.replace(partial, mark)  # the same files under a new release name
    stage_sources(D)
    check()


def back():
    """Swap the rack with the one the last update replaced, for going back to the code that used it.
    The kept rack stays where it is until the current one is out of the way."""
    previous = checked_path(ROOT, PREVIOUS)
    if not checked_path(previous, MARK).is_file():
        if D.exists() and not (D / MARK).is_file():
            raise FileNotFoundError("This rack was put together by hand: setup only added the rebuilt instruments "
                                    "(NAME/sound-N in .runtime), so there is no earlier rack to go back to.")
        raise FileNotFoundError("No earlier rack to go back to")
    pending = checked_path(ROOT, NEXT)
    if pending.exists():
        shutil.rmtree(pending)  # recover() must not take a half built update for the rack to restore
    set_aside(ROOT)
    current, outgoing = checked_path(ROOT, ".runtime"), checked_path(ROOT, OUTGOING)
    try:
        previous.rename(current)
    except OSError:
        outgoing.rename(current)
        raise
    retire(ROOT)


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
    """False for a rack put together by hand, which only gets the rebuilt instruments added."""
    if os.environ.get("PAWMUSIC_HOME"):
        raise ValueError("Unset PAWMUSIC_HOME before setup")
    recover(ROOT)
    if D.exists() and not (D / MARK).is_file():
        add_rebuilt(cache, offline)
        return False
    if D != ROOT / ".runtime":
        raise ValueError("Unset PAWMUSIC_HOME before setup")
    if D.exists():
        update(cache, offline)
        return True
    ensure_fresh(ROOT)
    seven_zip()
    _, groups = plan()
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".studio-stage-") as tmp:
        pending = Path(tmp).resolve() / "runtime"
        pending.mkdir()
        fetch(pending, cache, offline, groups)
        for name in LOCKS:
            if not checked_path(ROOT, "build/Sources/" + name).exists():
                stage(name, pending / "Sources" / name)
        (pending / MARK).write_text(TAG, encoding="ascii")
        ensure_fresh(ROOT)
        pending.rename(D)
    check()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "install", "check", "prove", "back"))
    parser.add_argument("--cache", type=Path, default=ROOT / "work/downloads")
    parser.add_argument("--offline", action="store_true", help="require all archives in cache")
    args = parser.parse_args()
    if args.action == "plan":
        archives, _ = plan()
        for spec in archives.values():
            release = f"https://github.com/{REPO}/releases/download/{spec.get('tag', TAG)}/"
            print(spec["bytes"], spec["sha256"], spec.get("url") or release + spec["file"])
        print("Total bytes:", sum(v["bytes"] for v in archives.values()))
        return
    if not __debug__ or sys.platform != "win32" or sys.maxsize < 2**32:
        raise SystemExit("Use Windows x64 and non-optimized Python")
    if args.action == "install":
        if not install(args.cache.resolve(), args.offline):
            return
        from plugin_host import host_binary

        print("Building the plug-in host (a few minutes the first time)", flush=True)
        host_binary()
    elif args.action == "back":
        recover(ROOT)
        back()
        print("The earlier rack is back in .runtime. Check out the code it belongs to before running setup.cmd,"
              " which would update it again.")
    else:
        recover(ROOT)
        check()
    if args.action in ("install", "prove"):
        from studio_proof import prove
        prove()
    print("Optional: Flint (Emilyguitar) and Valhalla Supermassive are not in the distribution. See STUDIO.md.")
    if fx.is_file():
        print("External Supermassive matches legacy version:", digest(fx) == refs["Supermassive"]["sha256"])


if __name__ == "__main__":
    main()
