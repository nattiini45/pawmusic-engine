"""Run one effect chain in a process of its own.

python fx_host.py CHAIN.json INPUT.wav OUTPUT.wav

perform.run_host calls this for chains that contain a plug-in at an arbitrary
path, so a plug-in that crashes or hangs cannot take a render down with it.
"""

import json
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))

import perform
import plugin_host
import vst_host


def main(argv):
    if len(argv) != 4:
        sys.stderr.write(__doc__)
        return 2
    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    x, rate = sf.read(argv[2], always_2d=True, dtype="float32")
    if rate != perform.S:
        raise ValueError(f"expected {perform.S} Hz, got {rate}")
    with vst_host.collect_notes() as notes:
        if request.get("daw") is not None:
            import daw

            daw_args = dict(request["daw"])
            clock = daw_args.pop("clock", None)
            clock = plugin_host.Clock(**clock) if clock else None
            stages = daw._resolve_fx_stages(request["stages"], in_host=True, clock=clock)
            y = daw._apply_fx_stages_automated(x, stages, **daw_args)
        else:
            y = perform.chain_in_process(request, x)
    if notes and request.get("notes"):
        Path(request["notes"]).write_text(json.dumps(notes), encoding="utf-8")
    sf.write(argv[3], y, perform.S, subtype="FLOAT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
