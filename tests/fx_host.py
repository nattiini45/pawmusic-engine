"""Verification for the out-of-process effect host.

The builtin path needs no plug-in; with a rack installed the real-plug-in checks run as well.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

import perform

t = np.arange(48000, dtype=np.float32) / 48000
x = np.stack([0.25 * np.sin(2 * np.pi * 440 * t), 0.25 * np.sin(2 * np.pi * 660 * t)], axis=1).astype("f")
stage = [{"fx": "Gain", "gain_db": -6.0206}]

hosted = perform.run_host({"stages": stage}, x)
assert hosted.shape == x.shape, hosted.shape
assert abs(float(np.max(np.abs(hosted))) - 0.125) < 1e-3, float(np.max(np.abs(hosted)))

direct = perform.chain_in_process({"stages": stage}, x)
assert float(np.max(np.abs(hosted - direct))) < 1e-6

# a chain without a plug-in path still runs in this process
assert not perform.needs_host({"stages": stage})
assert float(np.max(np.abs(perform.chain({"stages": stage}, x) - direct))) < 1e-6

# numpy scalars survive the request file
np_stage = [{"fx": "Gain", "gain_db": np.float32(-6.0206)}]
assert float(np.max(np.abs(perform.run_host({"stages": np_stage}, x) - direct))) < 1e-6

# a plug-in path is checked here, before anything is spawned
for bad in (ROOT / "nope.vst3", "nope.vst3"):
    try:
        perform.run_host({"stages": [{"vst_path": str(bad)}]}, x)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError(f"expected FileNotFoundError for {bad}")

# a stage that is not an object is refused with a clear error
for bad_spec in ({"stages": [None]}, {"stages": ["vst_path"]}, {"stages": "Gain"}, {}):
    try:
        perform.chain(bad_spec, x)
    except TypeError:
        pass
    else:
        raise AssertionError(f"expected TypeError for {bad_spec!r}")

# a hanging child is stopped and reported
try:
    perform.run_host({"stages": stage}, x, timeout=0.0)
except RuntimeError as exc:
    assert "timed out" in str(exc), str(exc)
else:
    raise AssertionError("expected a timeout")

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    os.environ["PAWMUSIC_TRUSTED_PLUGIN_DIRS"] = json.dumps([tmp])
    fake = tmp_path / "fake.vst3"
    fake.write_bytes(b"not a plug-in")

    # a file that is not a plug-in fails in the child, and the caller survives
    try:
        perform.run_host({"stages": [{"vst_path": str(fake)}]}, x)
    except RuntimeError as exc:
        assert "effect host failed" in str(exc), str(exc)
    else:
        raise AssertionError("expected the host to fail on a file that is not a plug-in")

    # a named preset that loads a plug-in from a path is hosted too: in this process it would raise ImportError
    presets = tmp_path / "presets"
    (presets / "chains").mkdir(parents=True)
    (presets / "chains" / "Hosted.json").write_text(
        json.dumps({"name": "Hosted", "stages": [{"vst_path": str(fake)}]}), encoding="utf-8"
    )
    kept = perform.PRESETS
    perform.PRESETS = presets
    try:
        assert perform.needs_host("Hosted")
        try:
            perform.chain("Hosted", x)
        except RuntimeError as exc:
            assert "effect host failed" in str(exc), str(exc)
        else:
            raise AssertionError("expected the hosted preset to run in the host")
    finally:
        perform.PRESETS = kept

# with a rack: a real effect plug-in renders the same in the host and in this process
effect = next((f for f in (perform.D / "Dragonfly").rglob("DragonflyRoomReverb.vst3") if f.is_file()), None)
if effect is None:
    print("no rack: real plug-in checks skipped")
else:
    os.environ["PAWMUSIC_TRUSTED_PLUGIN_DIRS"] = json.dumps([str(perform.D)])
    spec = {"stages": [{"vst_path": str(effect)}]}
    assert perform.needs_host(spec)
    real = perform.run_host(spec, x)
    assert float(np.max(np.abs(real))) > 1e-4, "silent"
    assert float(np.max(np.abs(real - perform.chain_in_process(spec, x)))) < 1e-6
    cedar = perform.plugin("Cedar")
    if cedar.is_file():
        try:
            perform.stages({"stages": [{"vst_path": str(cedar)}]})
        except ValueError as exc:
            assert "instrument" in str(exc), str(exc)
        else:
            raise AssertionError("expected an instrument to be refused")

# the DAW keeps a plain chain in this process and sends only a plug-in path to the host
import daw

plain_chain = daw._apply_fx(x, stage)
assert float(np.max(np.abs(plain_chain - direct))) < 1e-6

with tempfile.TemporaryDirectory() as tmp:
    fake = Path(tmp) / "fake.vst3"
    os.environ["PAWMUSIC_TRUSTED_PLUGIN_DIRS"] = json.dumps([tmp])
    fake.write_bytes(b"not a plug-in")
    try:
        daw._resolve_fx_stages([{"vst_path": str(fake)}])
    except ValueError as exc:
        assert "_apply_fx" in str(exc), str(exc)
    else:
        raise AssertionError("expected the low-level resolver to refuse a path stage")
    assert float(np.max(np.abs(daw._apply_fx(x, [{"fx": "Gain", "gain_db": -6.0206}]) - direct))) < 1e-6

print("PASS fx_host")
