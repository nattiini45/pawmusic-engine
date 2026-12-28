"""Unified headless producer CLI for PawMusic.

Groups: studio | project | midi | daw | ingest | recover | remote | compare | perform | instruments | samples | sources | desk | machines
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

GROUPS = {
    "studio": "studio_dist.py",
    "project": "project.py",
    "midi": "midi_ops.py",
    "daw": "daw.py",
    "ingest": "ingest.py",
    "recover": "recovery.py",
    "remote": "remote.py",
    "compare": "compare.py",
    "perform": "perform.py",
    "instruments": "instruments.py",
    "samples": "samples.py",
    "sources": "sources.py",
    "desk": "desk.py",
    "machines": "machines.py",
}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print("usage: paw.py {" + ",".join(GROUPS) + ",session} [args...]")
        return 0
    group, rest = args[0], args[1:]
    if group == "session":
        import subprocess
        connector = TOOLS_DIR.parent / "integrations/minimax-code/miniapp/node/pawmusic-mcp.mjs"
        return subprocess.call(["node", str(connector), "--action", *rest])
    if group not in GROUPS:
        raise SystemExit(f"Unknown command group {group!r}; choose from {sorted(GROUPS)}")
    target = TOOLS_DIR / GROUPS[group]
    import outputs

    try:
        notes = outputs.vet([group, *rest])
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    with outputs.one_step(notes):
        sys.argv = [str(target), *rest]
        runpy.run_path(str(target), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
