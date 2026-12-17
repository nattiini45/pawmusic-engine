"""Per-checkout runtime. Do not edit the installed workstation configuration."""

import os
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


def plugin(name):
    return D / name / (name + ".vst3") / "Contents/x86_64-win" / (name + ".vst3")
