"""Per-checkout runtime. Do not edit the installed workstation configuration."""

import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = Path(os.environ.get("PAWMUSIC_HOME", ROOT / ".runtime")).resolve()
fx = Path(
    os.environ.get(
        "PAWMUSIC_SUPERMASSIVE",
        Path(os.environ.get("CommonProgramFiles", ""))
        / "VST3/ValhallaSupermassive.vst3",
    )
)
cfg = ROOT / "work/studio.xml"


def config():
    if cfg.exists():
        return
    cfg.parent.mkdir(exist_ok=True)
    ws = cfg.parent / "Workspace"
    ws.mkdir(exist_ok=True)
    root = ET.Element("lmms", version="1.2.2")
    ET.SubElement(
        root, "mixer", framesperaudiobuffer="512", audiodev="SDL", mididev="Dummy"
    )
    ET.SubElement(
        root,
        "paths",
        stkdir="data:/stk/rawwaves/",
        artwork="data:/themes/default/",
        workingdir=ws.as_posix() + "/",
        laddir=(D / "LMMS/plugins/ladspa").as_posix() + "/",
        vstdir=(D / "Dragonfly/dragonfly-reverb-3.2.10").as_posix() + "/",
    )
    ET.ElementTree(root).write(cfg, encoding="utf-8", xml_declaration=True)


LOCK = ROOT / "studio.lock.json"
# Written into a rack by setup once every pinned file in it is verified.
MARK = ".studio-distribution"


def revisions(name):
    """The sound revisions (engine/CONTRACT.md, "Sound revisions") for which setup ships a rebuilt instrument."""
    try:
        rebuilt = json.loads(LOCK.read_text(encoding="utf-8")).get("rebuilt") or {}
    except FileNotFoundError:
        return []
    return sorted(int(revision) for revision, voices in rebuilt.items() if name in voices)


def rebuilt_path(name, revision):
    return f"{name}/sound-{revision}/{name}.vst3/Contents/x86_64-win/{name}.vst3"


def plugin(name, sound=1):
    """Where the installed instrument lies that plays a sound revision: its newest rebuild up to that
    revision, else its first build. sound=None asks for the newest there is."""
    due = [revision for revision in revisions(name) if sound is None or revision <= sound]
    if due:
        return D / rebuilt_path(name, due[-1])
    return D / name / (name + ".vst3") / "Contents/x86_64-win" / (name + ".vst3")


class SetupNeeded(FileNotFoundError):
    """A track plays a rebuilt instrument that isn't installed; setup.cmd adds it."""


def source_files(name):
    """The files in plugins/ an instrument is built from: its own, and the shared ones they pull in."""
    folder, common = ROOT / "plugins" / name, ROOT / "plugins/common"
    todo = [folder / file for file in (name + ".cpp", "DistrhoPluginInfo.h", "bank.py", "samples.json")]
    found = set()
    while todo:
        path = todo.pop()
        if path in found or not path.is_file():
            continue
        found.add(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".py":
            wanted = [module + ".py" for module in re.findall(r"^\s*(?:import|from)\s+(\w+)", text, re.M)]
        else:
            wanted = re.findall(r'^\s*#include\s+"([^"]+)"', text, re.M)
        todo.extend(home / file for file in wanted for home in (folder, common))
    return sorted(found, key=lambda path: path.relative_to(ROOT).as_posix())


def source_fingerprint(name):
    """What an instrument was built from, whatever the checkout's line endings."""
    value = hashlib.sha256()
    for path in source_files(name):
        value.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        value.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return value.hexdigest()
