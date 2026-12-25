"""Launch PawMusic console tools quietly only for Windows Studio jobs."""

import os
import subprocess as sp
from pathlib import Path


def _options(options):
    if os.name == "nt" and os.environ.get("PAWMUSIC_STUDIO_CHILD") == "1":
        flags = options.get("creationflags", 0)
        if flags & sp.DETACHED_PROCESS:
            # Give SSH and its proxy descendants a shared, invisible console.
            startup = options.get("startupinfo") or sp.STARTUPINFO()
            startup.dwFlags |= sp.STARTF_USESHOWWINDOW
            startup.wShowWindow = sp.SW_HIDE
            options["startupinfo"] = startup
            flags = (flags & ~sp.DETACHED_PROCESS) | sp.CREATE_NEW_CONSOLE
        if not flags & sp.CREATE_NEW_CONSOLE:
            flags |= sp.CREATE_NO_WINDOW
        options["creationflags"] = flags
    return options


def system_tool(name):
    """A Windows system program by full path: a bare name also finds a file of that name in the working folder."""
    root = Path(os.environ.get("SystemRoot") or "")
    if not (root.is_absolute() and (root / "System32" / name).is_file()):
        root = Path("C:/Windows")
    return str(root / "System32" / name)


def run_child(*args, **kwargs):
    return sp.run(*args, **_options(kwargs))


def open_child(*args, **kwargs):
    return sp.Popen(*args, **_options(kwargs))
