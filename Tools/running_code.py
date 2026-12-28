"""Whether the PawMusic files on disk are still the ones this process loaded.

Studio's helper keeps running while an update changes the files under it. It goes on rendering with the code
it loaded, so that code, not the folder, names what it renders, and the helper restarts when it sees the
difference. A change stays seen: by then a module may already have been loaded from the new files.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
UPDATED = "PawMusic was updated while this process was running. Restart PawMusic."
# Parts Studio offers only where the file is, and reads afresh for every request: one changing before this
# process has loaded it is not an update.
OPTIONAL = ("range_takes.py",)


def files(root: Path = ROOT) -> list[Path]:
    """Every file that decides what a render sounds like and is loaded or built from at run time."""
    tools = root / "Tools"
    return sorted([
        *tools.rglob("*.py"), *(root / "colab").rglob("*.py"),
        *(p for folder in (tools / "classic", tools / "pawhost") for p in folder.rglob("*") if p.suffix in (".cpp", ".h")),
        root / "engine" / "tools.json", root / "engine" / "paw-core.wasm",
    ])


class Snapshot:
    def __init__(self, listing):
        self._listing = listing
        self._signature = self._stat()
        self._loaded = self._read()
        self._changed = False

    def _stat(self) -> tuple:
        found = []
        for path in self._listing():
            try:
                st = path.stat()
                found.append((str(path), st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino))
            except OSError:
                found.append((str(path), None))
        return tuple(found)

    def _read(self) -> dict[str, str]:
        found = {}
        for path in self._listing():
            try:
                found[str(path)] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            except OSError:
                found[str(path)] = "unreadable" if path.exists() else "missing"
        return found

    def changed(self) -> bool:
        if not self._changed:
            signature = self._stat()
            if signature != self._signature:
                # A touched or rewritten file with the same content is not an update.
                self._changed = self._differs()
                self._signature = signature
        return self._changed

    def _differs(self) -> bool:
        now = self._read()
        different = {path for path in {*now, *self._loaded} if now.get(path) != self._loaded.get(path)}
        if not different:
            return False
        loaded = {str(getattr(module, "__file__", None)) for module in list(sys.modules.values())}
        return any(Path(path).name not in OPTIONAL or path in loaded for path in different)


engine = Snapshot(files)


def changed() -> bool:
    return engine.changed()
