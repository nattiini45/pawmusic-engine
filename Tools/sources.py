"""Verify or stage approved local source folders. No network, installer or archive extraction."""

import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from layout import ROOT

LOCKS = {name: ROOT / "plugins" / name / "samples.json" for name in ("Breaker", "Axle")}
LOCKS["Ixox"] = ROOT / "locks/Ixox.source.json"
SOURCES = ROOT / "build/Sources"


def checked_path(root, member):
    win = PureWindowsPath(member)
    if not win.parts or win.anchor or ".." in win.parts or ":" in member or "\\" in member:
        raise ValueError(f"Unsafe member: {member}")
    node = root
    for part in win.parts:
        node /= part
        if node.is_symlink() or getattr(node, "is_junction", lambda: False)():
            raise ValueError(f"Linked member: {member}")
    if not node.resolve().is_relative_to(root):
        raise ValueError(f"Outside source: {member}")
    return node


def verify_source(name, directory, *, copy_to=None):
    """Check only locked members. Pickups can also be supplied as a flattened bank."""
    if directory.is_symlink():
        raise ValueError("Linked source directory")
    root = directory.resolve(strict=True)
    members = json.loads(LOCKS[name].read_text(encoding="utf-8"))["files"]
    if not members or "LICENSE" not in members:
        raise ValueError("Incomplete source lock")
    seen = set()
    for member, digest in members.items():
        path = checked_path(root, member)
        target = member if name == "Ixox" else path.name
        if target.casefold() in seen:
            raise ValueError(f"Duplicate destination: {target}")
        seen.add(target.casefold())
        if not path.exists() and name != "Ixox":
            path = checked_path(root, target)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} source: {member}")
        data = path.read_bytes()
        if path.suffix.lower() not in {".wav", ".flac"}:
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Digest mismatch: {member}")
        if copy_to is not None:
            dest = checked_path(copy_to, target)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as output:
                output.write(data)
    return len(seen)


def stage(name, directory):
    parent = checked_path(ROOT, "build/Sources")
    dest = checked_path(parent, name)
    if dest.exists():
        raise FileExistsError(f"Refusing to replace {dest}")
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix="staging-") as temporary:
        pending = Path(temporary).resolve() / name
        verify_source(name, directory, copy_to=pending)
        verify_source(name, pending)
        if dest.exists():
            raise FileExistsError(dest)
        pending.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "check"))
    parser.add_argument("name", choices=sorted(LOCKS))
    parser.add_argument("directory", nargs="?", type=Path)
    args = parser.parse_args()
    target = args.directory or SOURCES / args.name
    if args.action == "stage":
        if not args.directory:
            parser.error("stage requires an approved local source directory")
        target = stage(args.name, args.directory)
    print(f"{args.name}: {verify_source(args.name, target)} locked files verified in {target}")


if __name__ == "__main__":
    main()
