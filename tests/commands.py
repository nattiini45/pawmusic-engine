"""Independent CLI inventory and argument validation for the UI and connector."""
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import commands

EXPECTED = {
    "studio": "plan install check prove back",
    "project": ("init status memory add-track update-track remove-track lock unlock verify-locks "
                "set-tempo snapshot branch checkout branches log set-sections undo redo restore-snapshot"),
    "midi": "inspect from-json to-json transpose slice rearrange split merge quantize humanize validate abc-to-midi",
    "daw": "render export-dawproject export-mmp",
    "ingest": "import-audio devices record hum-to-midi",
    "remote": "start status models stop load unload lego repaint generate transcribe midi-gen push-notebook",
    "perform": "play chain list",
    "instruments": "build test install",
    "samples": "check list pack restore",
    "sources": "stage check",
    "desk": "brief record",
    "machines": "",
    "compare": "",
    "recover": "",
}


def audit(event, args):
    if event in {"subprocess.Popen", "os.system", "socket.connect"}:
        raise AssertionError(event)
    if event == "exec" and str(commands.TOOLS) in args[0].co_filename:
        raise AssertionError("Discovery executed an engine module.")
    if event == "open" and args[1] and any(k in args[1] for k in "aw+"):
        raise AssertionError("Discovery wrote a file.")


if __name__ == "__main__":
    sys.addaudithook(audit)
    start = time.monotonic()
    registry = commands.discover()
    schemas = commands.connector(registry)
    expected = {group + "." + op if op else group
                for group, operations in EXPECTED.items() for op in operations.split() or [""]}
    assert set(schemas) == expected, expected ^ set(schemas)
    for op, schema in schemas.items():
        fields = {}
        for key, prop in schema["properties"].items():
            value = {"integer": 3, "number": -1.5, "boolean": True, "string": "song & take", "array": ["a", "b"]}[prop["type"]]
            fields[key] = "demo" if key == "session" else prop.get("enum", [value])[0]
        args = commands.compile_args(registry, op, fields)
        assert args[0] == op.partition(".")[0]
        if "." in op:
            assert op.partition(".")[2] in args
    for op, values in [
        ("other", {}), ("remote.start", {"session": "bad session"}), ("project.snapshot", {}),
        ("project.status", {"song_dir": "--help"}), ("project.status", {"song_dir": "demo", "extra": 1}),
        ("daw.render", {"song_dir": "demo", "start-bar": float("inf")}),
        ("remote.start", {"colab-bin": "not-configured"}),
    ]:
        try:
            commands.compile_args(registry, op, values)
        except ValueError:
            continue
        raise AssertionError(op)
    print(f"PASS {len(schemas)} native commands, {sum(map(len, registry.values()))} fields in {time.monotonic() - start:.2f}s")
