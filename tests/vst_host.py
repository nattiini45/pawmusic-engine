"""Verification for the out-of-process VST3 host (Tools/vst_host.py, Tools/daw.py).

No VST3 runtime is installed in this checkout: the tests use a stub plug-in host
module that stands in for Tools/plugin_host.py in the child process (through a
sitecustomize on PYTHONPATH) and the same stub injected into
plugin_host.load_plugin for in-process comparisons.

Covers: explicit mode resolution (in-process default/fallback vs process),
audio identity and frame/tail alignment between hosted and in-process renders,
the disabled path staying byte-identical, crash, hang and load failures failing
only their own track with a clear error in the render receipt while the rest of
the song renders, and the documented in-process fallback.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess as sp
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

import daw
import midi_ops
import project
import vst_host

S = 48000
BLOCK = 64

STUB_SOURCE = '''
import dataclasses
import hashlib
import os
import struct
import time
from pathlib import Path

import numpy as np


@dataclasses.dataclass
class Clock:
    tempo: float
    numerator: int = 4
    denominator: int = 4
    loop: tuple = None


def _class(path):
    return hashlib.md5(Path(path).stem.lower().encode()).hexdigest().upper()


class _Plugin:
    def __init__(self, path, clock=None):
        self.path = str(path)
        self.clock = clock
        self.parameters = {"gain_db": 0.0, "tail_frames": 0.0, "mono": 0.0}
        self.gain_db = 0.0
        self.tail_frames = 0.0
        self.mono = 0.0
        self.name = Path(path).stem
        self._comp = b"default"

    @property
    def preset_data(self):
        head = b"VST3" + struct.pack("<i", 1) + _class(self.path).encode() + struct.pack("<q", 48 + len(self._comp))
        return head + self._comp + b"List" + struct.pack("<i", 1) + b"Comp" + struct.pack("<qq", 48, len(self._comp))

    @preset_data.setter
    def preset_data(self, data):
        if data[8:40].decode() != _class(self.path):
            raise RuntimeError("Failed to set preset data")
        self._comp = data[48:struct.unpack("<q", data[40:48])[0]]
        if self._comp == b"octave" and self.gain_db:
            raise RuntimeError("state must load before params")

    def __call__(self, msgs, duration=0.0, sample_rate=48000, num_channels=2, buffer_size=64, reset=True, start=0):
        if os.environ.get("FAKE_PLUGIN_CHILD"):
            Path(self.path + ".called").write_text("1", encoding="utf-8")
        low = self.path.lower()
        if "crash" in low:
            Path(self.path + ".crash-started").write_text("1", encoding="utf-8")
            os._exit(139)
        if "hang" in low:
            Path(self.path + ".hang-started").write_text("1", encoding="utf-8")
            time.sleep(30.0)
        freq = 220.0
        for m in msgs:
            if getattr(m, "type", None) == "note_on" and getattr(m, "velocity", 0) > 0:
                freq = 440.0 * (2.0 ** ((m.note - 69) / 12.0))
                break
        if self._comp == b"octave":
            freq *= 2.0
        n = max(0, int(round(float(duration) * int(sample_rate))) + int(getattr(self, "tail_frames", 0.0) or 0.0))
        t = np.arange(n, dtype=np.float32) / np.float32(sample_rate)
        scale = np.float32(0.2 * (10.0 ** (float(getattr(self, "gain_db", 0.0)) / 20.0)))
        two_pi = np.float32(2.0 * np.pi)
        left = scale * np.sin(two_pi * np.float32(freq) * t)
        right = scale * np.sin(two_pi * np.float32(freq * 1.5) * t)
        if getattr(self, "mono", 0.0):
            return np.asarray(left[None, :], dtype=np.float32)
        return np.asarray(np.stack([left, right], axis=0), dtype=np.float32)


def load_plugin(path, plugin_name=None, clock=None):
    if "unloadable" in str(path).lower():
        raise RuntimeError("fake plug-in failed to load")
    return _Plugin(path, clock)


def source_hash():
    return "stub"
'''


@contextmanager
def _environment(**updates):
    old = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


# Makes a child interpreter that has this folder on PYTHONPATH use the stub as plugin_host.
STUB_SITE = '''
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("plugin_host", Path(__file__).with_name("stub_host.py"))
sys.modules["plugin_host"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules["plugin_host"])
'''


@contextmanager
def _fake_in_process(fake_module):
    saved = vst_host.plugin_host.load_plugin
    vst_host.plugin_host.load_plugin = fake_module.load_plugin
    try:
        yield
    finally:
        vst_host.plugin_host.load_plugin = saved


def _hosted_env(stub_dir: Path):
    old = os.environ.get("PYTHONPATH")
    path = str(stub_dir) + (os.pathsep + old if old else "")
    return _environment(
        PYTHONPATH=path,
        PAWMUSIC_VST_HOST=None,
        PAWMUSIC_VST_HOST_TIMEOUT=None,
        FAKE_PLUGIN_CHILD="1",
    )


def _load_fake(stub_file: Path):
    spec = importlib.util.spec_from_file_location("fake_plugin_host_for_daw", stub_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _expected_raw(duration_s: float, note: int = 69, gain_db: float = -6.0, tail_frames: int = 0) -> np.ndarray:
    n = max(0, int(round(float(duration_s) * S)) + int(tail_frames))
    freq = 440.0 * (2.0 ** ((note - 69) / 12.0))
    t = np.arange(n, dtype=np.float32) / np.float32(S)
    scale = np.float32(0.2 * (10.0 ** (float(gain_db) / 20.0)))
    two_pi = np.float32(2.0 * np.pi)
    left = scale * np.sin(two_pi * np.float32(freq) * t)
    right = scale * np.sin(two_pi * np.float32(freq * 1.5) * t)
    return np.ascontiguousarray(np.stack([left, right], axis=0).T, dtype=np.float32)


def _make_song(base: Path, folder: str, display: str, plug_path: Path | None, plug_params: dict | None = None) -> Path:
    song = base / folder
    project.init_song(song, name=display, bpm=120.0, key="C", bars=1)
    midi_ops.from_json(
        {"bpm": 120, "notes": [{"beat": 0.0, "dur": 1.0, "pitch": 69, "vel": 100}]},
        song / "midi/plug.mid",
    )
    midi_ops.from_json(
        {"bpm": 120, "notes": [{"beat": 0.25, "dur": 0.75, "pitch": 60, "vel": 90}]},
        song / "midi/bed.mid",
    )
    if plug_path is not None:
        project.add_track(
            song,
            "plug",
            "midi",
            "midi/plug.mid",
            engine={"type": "vst3", "path": str(plug_path), "params": plug_params or {"gain_db": -6.0}},
            gain_db=-3.0,
            pan=0.2,
        )
    project.add_track(
        song,
        "bed",
        "midi",
        "midi/bed.mid",
        engine={"type": "synth", "name": "sine", "preset": None, "params": {}},
    )
    data = project.load_song(song)
    data["master"]["ceiling_db"] = None
    data["master"]["tail_pad_s"] = 0.5
    project.save_song(song, data)
    return song


with tempfile.TemporaryDirectory() as tmp, _environment(PAWMUSIC_TRUSTED_PLUGIN_DIRS=json.dumps([tmp])):
    tmp_path = Path(tmp)
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    stub_file = stub_dir / "stub_host.py"
    stub_file.write_text(STUB_SOURCE, encoding="utf-8")
    (stub_dir / "sitecustomize.py").write_text(STUB_SITE, encoding="utf-8")
    fake_module = _load_fake(stub_file)

    # ------------------------------------------------------------------
    # 1. Explicit mode and timeout resolution
    # ------------------------------------------------------------------
    with _environment(PAWMUSIC_VST_HOST=None, PAWMUSIC_VST_HOST_TIMEOUT=None):
        assert vst_host.resolve_mode() == ("in-process", "default"), vst_host.resolve_mode()
        assert vst_host.resolve_mode("process") == ("process", "argument")
        assert vst_host.resolve_mode("in-process") == ("in-process", "argument")
        assert vst_host.resolve_timeout() == vst_host.DEFAULT_TIMEOUT
        assert vst_host.resolve_timeout(2.5) == 2.5
    with _environment(PAWMUSIC_VST_HOST="process", PAWMUSIC_VST_HOST_TIMEOUT="12.5"):
        assert vst_host.resolve_mode() == ("process", f"environment:{vst_host.MODE_ENV}")
        assert vst_host.resolve_mode("in-process") == ("in-process", "argument")
        assert vst_host.resolve_timeout() == 12.5
        assert vst_host.resolve_timeout(3.0) == 3.0
    for bad in ("bogus", "", "off"):
        try:
            vst_host.resolve_mode(bad)
        except ValueError as exc:
            assert "Unknown VST host mode" in str(exc), str(exc)
        else:
            raise AssertionError(f"expected ValueError for mode {bad!r}")
    for bad in (0.0, -1.0, "nope"):
        try:
            vst_host.resolve_timeout(bad)
        except ValueError as exc:
            assert "positive number" in str(exc), str(exc)
        else:
            raise AssertionError(f"expected ValueError for timeout {bad!r}")

    # ------------------------------------------------------------------
    # 2. Hosted plug-in audio matches the in-process plug-in and frame/tail handling
    # ------------------------------------------------------------------
    fake_plugin = tmp_path / "fake.vst3"
    fake_plugin.write_bytes(b"not a real vst3; the stub host ignores contents")
    host_song = _make_song(tmp_path, "HostSong", "Host Song", fake_plugin)
    bar_s = 4 * (60.0 / 120.0)
    timeline_frames = int(round((1 * bar_s + 0.5) * S))
    duration_s = timeline_frames / S
    song_track = project.load_song(host_song)["tracks"]["plug"]

    # Build the same messages the engine passes to the plug-in.
    doc = midi_ops.read_midi(host_song / "midi/plug.mid")
    msgs = daw._midi_doc_to_seconds_messages(doc, 120.0)
    with _hosted_env(stub_dir):
        direct = vst_host.run_vst3_track(song_track["engine"], msgs, duration_s, timeout=20.0)
    expected = _expected_raw(duration_s)
    assert direct.shape == expected.shape == (timeline_frames, 2), (direct.shape, expected.shape)
    assert direct.dtype == np.float32
    assert float(np.max(np.abs(direct - expected))) < 1e-7, float(np.max(np.abs(direct - expected)))

    with _fake_in_process(fake_module):
        direct_inproc = daw._render_raw_track(
            host_song, song_track, 120.0, bar_s, timeline_frames, 0, timeline_frames,
            vst_host_mode="in-process",
        )
    with _hosted_env(stub_dir):
        direct_hosted = daw._render_raw_track(
            host_song, song_track, 120.0, bar_s, timeline_frames, 0, timeline_frames,
            vst_host_mode="process", vst_host_timeout=20.0,
        )
    assert direct_hosted.shape == direct_inproc.shape == expected.shape
    assert float(np.max(np.abs(direct_hosted - direct_inproc))) < 1e-7
    assert float(np.max(np.abs(direct_hosted - expected))) < 1e-7

    # A plug-in print longer or shorter than the timeline keeps the in-process tail behaviour.
    for tail_frames in (4800, -4800):
        tail_track = dict(song_track)
        tail_track["engine"] = {
            "type": "vst3",
            "path": str(fake_plugin),
            "params": {"gain_db": -6.0, "tail_frames": float(tail_frames)},
        }
        with _fake_in_process(fake_module):
            inproc_tail = daw._render_raw_track(
                host_song, tail_track, 120.0, bar_s, timeline_frames, 0, timeline_frames,
                vst_host_mode="in-process",
            )
        with _hosted_env(stub_dir):
            hosted_tail = daw._render_raw_track(
                host_song, tail_track, 120.0, bar_s, timeline_frames, 0, timeline_frames,
                vst_host_mode="process", vst_host_timeout=20.0,
            )
        assert hosted_tail.shape == inproc_tail.shape == (timeline_frames, 2), (hosted_tail.shape, inproc_tail.shape)
        assert float(np.max(np.abs(hosted_tail - inproc_tail))) < 1e-7
        expected_tail = _expected_raw(duration_s, tail_frames=tail_frames)
        if tail_frames > 0:
            assert float(np.max(np.abs(hosted_tail - expected_tail[:timeline_frames]))) < 1e-7
        else:
            assert float(np.max(np.abs(hosted_tail[: len(expected_tail)] - expected_tail))) < 1e-7
            assert float(np.max(np.abs(hosted_tail[len(expected_tail):]))) == 0.0

    # ------------------------------------------------------------------
    # 3. Full song render: hosted vs in-process audio is comparable (byte-identical)
    # ------------------------------------------------------------------
    (fake_plugin.parent / (fake_plugin.name + ".called")).unlink(missing_ok=True)
    with _environment(PAWMUSIC_VST_HOST=None, PAWMUSIC_VST_HOST_TIMEOUT=None), _fake_in_process(fake_module):
        r_inproc = daw.render_song(host_song, tag="inproc", use_cache=False, encode_flac=False, measure_loudness=False)
    assert "vst_host" not in r_inproc and "track_errors" not in r_inproc
    assert not (fake_plugin.parent / (fake_plugin.name + ".called")).exists()

    with _hosted_env(stub_dir):
        r_hosted = daw.render_song(
            host_song, tag="hosted", use_cache=False, encode_flac=False, measure_loudness=False,
            vst_host_mode="process", vst_host_timeout=20.0,
        )
    assert (fake_plugin.parent / (fake_plugin.name + ".called")).exists(), "child process did not call the plug-in"
    assert r_hosted["vst_host"]["mode"] == "process", r_hosted["vst_host"]
    assert r_hosted["vst_host"]["source"] == "argument", r_hosted["vst_host"]
    assert r_hosted["vst_host"]["timeout_s"] == 20.0
    assert r_hosted["track_errors"] == {}, r_hosted["track_errors"]
    assert set(r_hosted["track_stats"]) == {"plug", "bed"} == set(r_inproc["track_stats"])
    for key in ("master_peak_dbfs", "master_rms_dbfs", "track_stats", "return_stats"):
        assert r_hosted[key] == r_inproc[key], (key, r_hosted[key], r_inproc[key])
    m_in = Path(r_inproc["master_wav"]).read_bytes()
    m_host = Path(r_hosted["master_wav"]).read_bytes()
    assert m_host == m_in, "hosted and in-process masters differ"
    for name in ("plug", "bed"):
        s_in = (Path(r_inproc["master_wav"]).parent / "stems" / f"{name}.wav").read_bytes()
        s_host = (Path(r_hosted["master_wav"]).parent / "stems" / f"{name}.wav").read_bytes()
        assert s_host == s_in, f"stem {name} differs between hosted and in-process renders"

    # Range render with pre-roll: frame alignment across the child boundary matches in-process.
    with _environment(PAWMUSIC_VST_HOST=None), _fake_in_process(fake_module):
        rr_in = daw.render_song(
            host_song, tag="rinproc", use_cache=False, encode_flac=False, measure_loudness=False,
            start_bar=0.25, end_bar=0.75, preroll_s=0.1,
        )
    with _hosted_env(stub_dir):
        rr_host = daw.render_song(
            host_song, tag="rhosted", use_cache=False, encode_flac=False, measure_loudness=False,
            start_bar=0.25, end_bar=0.75, preroll_s=0.1, vst_host_mode="process", vst_host_timeout=20.0,
        )
    assert Path(rr_host["master_wav"]).read_bytes() == Path(rr_in["master_wav"]).read_bytes(), "range render differs"

    # ------------------------------------------------------------------
    # 4. Disabled path stays byte-identical (default == explicit in-process == env in-process)
    # ------------------------------------------------------------------
    with _environment(PAWMUSIC_VST_HOST=None, PAWMUSIC_VST_HOST_TIMEOUT=None), _fake_in_process(fake_module):
        r_default = daw.render_song(host_song, tag="same", use_cache=False, encode_flac=False, measure_loudness=False)
        default_master = Path(r_default["master_wav"]).read_bytes()
        default_receipt = (Path(r_default["master_wav"]).parent / "render_receipt.json").read_bytes()
    assert "vst_host" not in r_default and "track_errors" not in r_default
    with _fake_in_process(fake_module):
        with _environment(PAWMUSIC_VST_HOST=None):
            r_explicit_off = daw.render_song(
                host_song, tag="same", use_cache=False, encode_flac=False, measure_loudness=False,
                vst_host_mode="in-process",
            )
        with _environment(PAWMUSIC_VST_HOST="in-process"):
            r_env_off = daw.render_song(
                host_song, tag="same", use_cache=False, encode_flac=False, measure_loudness=False,
            )
    assert Path(r_explicit_off["master_wav"]).read_bytes() == default_master
    assert Path(r_env_off["master_wav"]).read_bytes() == default_master
    assert (Path(r_explicit_off["master_wav"]).parent / "render_receipt.json").read_bytes() == default_receipt
    assert (Path(r_env_off["master_wav"]).parent / "render_receipt.json").read_bytes() == default_receipt
    assert "vst_host" not in r_explicit_off and "track_errors" not in r_explicit_off
    assert "vst_host" not in r_env_off and "track_errors" not in r_env_off

    # The disabled cache key is the documented formula; only the process host adds a field.
    src = project.resolve_song_asset(host_song, song_track["source"])
    old_payload = {
        "source_sha256": project.file_sha256(src),
        "kind": song_track["kind"],
        "engine": song_track["engine"],
        "clips": song_track.get("clips"),
        "fx": song_track.get("fx") or [],
        "bpm": 120.0,
        "render_frames": timeline_frames,
        "engine_epoch": daw.ENGINE_CACHE_EPOCH,
        "engine_source": daw._engine_source_hash(),
        "plugin_host": daw.plugin_host.source_hash(),
    }
    old_key = hashlib.sha256(json.dumps(old_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    # The formula is that of a track saved before plug-ins were told the song; one that is told it has a key of its own.
    old_track = {key: value for key, value in song_track.items() if key != "plugin_print"}
    assert daw._track_cache_key(host_song, old_track, 120.0, timeline_frames, 0, timeline_frames) == old_key
    assert daw._track_cache_key(host_song, old_track, 120.0, timeline_frames, 0, timeline_frames, vst_host_mode="in-process") == old_key
    assert daw._track_cache_key(host_song, old_track, 120.0, timeline_frames, 0, timeline_frames, vst_host_mode="process") != old_key
    assert song_track["plugin_print"] == 2
    assert daw._track_cache_key(host_song, song_track, 120.0, timeline_frames, 0, timeline_frames) != old_key

    # An invalid explicit mode is refused rather than silently falling back.
    try:
        daw.render_song(host_song, tag="badmode", use_cache=False, encode_flac=False, measure_loudness=False, vst_host_mode="bogus")
    except ValueError as exc:
        assert "Unknown VST host mode" in str(exc), str(exc)
    else:
        raise AssertionError("expected ValueError for an unknown vst_host_mode")

    # ------------------------------------------------------------------
    # 5. Documented in-process fallback
    # ------------------------------------------------------------------
    # Environment asks for process, explicit argument selects the in-process fallback;
    # the child has no stub on PYTHONPATH and would fail on the fake .vst3, so success proves in-process ran.
    with _environment(PAWMUSIC_VST_HOST="process", PAWMUSIC_VST_HOST_TIMEOUT=None, PYTHONPATH=None), _fake_in_process(fake_module):
        r_fallback = daw.render_song(
            host_song, tag="fallback", use_cache=False, encode_flac=False, measure_loudness=False,
            vst_host_mode="in-process",
        )
    assert "vst_host" not in r_fallback and "track_errors" not in r_fallback
    assert Path(r_fallback["master_wav"]).read_bytes() == default_master

    # A song without VST3 tracks under process mode renders the same audio and records the explicit choice.
    plain_song = _make_song(tmp_path, "PlainSong", "Plain Song", None)
    with _environment(PAWMUSIC_VST_HOST=None):
        r_plain_default = daw.render_song(plain_song, tag="plain", use_cache=False, encode_flac=False, measure_loudness=False)
    plain_default = Path(r_plain_default["master_wav"]).read_bytes()
    with _hosted_env(stub_dir):
        r_plain_process = daw.render_song(
            plain_song, tag="plain", use_cache=False, encode_flac=False, measure_loudness=False,
            vst_host_mode="process",
        )
    assert Path(r_plain_process["master_wav"]).read_bytes() == plain_default
    assert r_plain_process["vst_host"]["mode"] == "process"
    assert r_plain_process["track_errors"] == {}

    # ------------------------------------------------------------------
    # 6. Crash, hang and load failures fail only their own track; the rest renders
    # ------------------------------------------------------------------
    crash_path = tmp_path / "crash.vst3"
    crash_path.write_bytes(b"crash stub")
    crash_song = _make_song(tmp_path, "CrashSong", "Crash Song", crash_path)
    ref_song = _make_song(tmp_path, "RefSong", "Ref Song", None)
    r_ref = daw.render_song(ref_song, tag="ref", use_cache=False, encode_flac=False, measure_loudness=False)
    ref_master = Path(r_ref["master_wav"]).read_bytes()
    ref_bed = (Path(r_ref["master_wav"]).parent / "stems" / "bed.wav").read_bytes()

    with _hosted_env(stub_dir):
        r_crash = daw.render_song(
            crash_song, tag="crash", use_cache=False, encode_flac=False, measure_loudness=False,
            vst_host_mode="process", vst_host_timeout=20.0,
        )
    assert (crash_path.parent / (crash_path.name + ".crash-started")).exists(), "crashing plug-in was never called"
    crash_err = r_crash["track_errors"].get("plug", "")
    assert "VST host failed" in crash_err and "139" in crash_err, crash_err
    assert "plug" not in r_crash["track_stats"], r_crash["track_stats"]
    assert "bed" in r_crash["track_stats"], r_crash["track_stats"]
    assert Path(r_crash["master_wav"]).read_bytes() == ref_master, "rest of the song did not render identically"
    assert (Path(r_crash["master_wav"]).parent / "stems" / "bed.wav").read_bytes() == ref_bed
    assert not (Path(r_crash["master_wav"]).parent / "stems" / "plug.wav").exists()

    hang_path = tmp_path / "hang.vst3"
    hang_path.write_bytes(b"hang stub")
    hang_song = _make_song(tmp_path, "HangSong", "Hang Song", hang_path)
    started = time.monotonic()
    with _hosted_env(stub_dir):
        r_hang = daw.render_song(
            hang_song, tag="hang", use_cache=False, encode_flac=False, measure_loudness=False,
            vst_host_mode="process", vst_host_timeout=2.0,
        )
    elapsed = time.monotonic() - started
    assert elapsed < 20.0, f"hanging host was not stopped promptly: {elapsed:.1f}s"
    assert (hang_path.parent / (hang_path.name + ".hang-started")).exists(), "hanging plug-in was never called"
    hang_err = r_hang["track_errors"].get("plug", "")
    assert "VST host timed out after 2 s" in hang_err, hang_err
    assert "bed" in r_hang["track_stats"]
    assert Path(r_hang["master_wav"]).read_bytes() == ref_master, "rest of the song did not render identically"

    # A plug-in that cannot load and one that returns the wrong channel count fail the track cleanly.
    for name, params, expect in (
        ("unloadable.vst3", None, "VST host failed"),
        ("mono.vst3", {"mono": 1.0}, "plug-in returned shape"),
    ):
        bad_path = tmp_path / name
        bad_path.write_bytes(b"bad stub")
        bad_song = _make_song(tmp_path, name.split(".")[0].title() + "Song", f"Bad {name}", bad_path, params)
        with _hosted_env(stub_dir):
            r_bad = daw.render_song(
                bad_song, tag="bad", use_cache=False, encode_flac=False, measure_loudness=False,
                vst_host_mode="process", vst_host_timeout=20.0,
            )
        err = r_bad["track_errors"].get("plug", "")
        assert expect in err, (name, err)
        assert "bed" in r_bad["track_stats"]
        assert Path(r_bad["master_wav"]).read_bytes() == ref_master

    # Direct API failure is a clear VstHostError (a RuntimeError).
    with _hosted_env(stub_dir):
        try:
            vst_host.run_vst3_track({"path": str(tmp_path / "unloadable.vst3"), "params": {}}, msgs, 0.1, timeout=20.0)
        except vst_host.VstHostError as exc:
            assert isinstance(exc, RuntimeError)
            assert "VST host failed" in str(exc), str(exc)
        else:
            raise AssertionError("expected VstHostError for a plug-in that cannot load")

    # ------------------------------------------------------------------
    # 7. CLI flag wiring
    # ------------------------------------------------------------------
    env = dict(os.environ)
    env["PYTHONPATH"] = str(stub_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.pop("PAWMUSIC_VST_HOST", None)
    env.pop("PAWMUSIC_VST_HOST_TIMEOUT", None)
    cp = sp.run(
        [
            sys.executable, "-B", str(ROOT / "Tools" / "daw.py"), "render", str(host_song),
            "--tag", "cli", "--no-cache", "--no-flac", "--no-loudness",
            "--vst-host", "process", "--vst-host-timeout", "20",
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert cp.returncode == 0, cp.stderr[-1000:]
    cli_receipt = json.loads((host_song / "renders" / "cli" / "render_receipt.json").read_text(encoding="utf-8"))
    assert cli_receipt["vst_host"]["mode"] == "process", cli_receipt.get("vst_host")
    assert cli_receipt["track_errors"] == {}
    assert (host_song / "renders" / "cli" / "master.wav").read_bytes() == m_in

    # ------------------------------------------------------------------
    # 8. Saved plug-in sound: recalled before params in both hosts; bad states and names refused
    # ------------------------------------------------------------------
    import base64
    import plugin_paths

    probe = fake_module.load_plugin(fake_plugin)
    probe._comp = b"octave"
    captured = plugin_paths.make_state(probe.preset_data, {"name": "fake"})
    state_track = dict(song_track, engine={**song_track["engine"], "state": captured})
    assert plugin_paths.checked_engine(state_track["engine"])["state"] == captured
    with _fake_in_process(fake_module):
        state_inproc = daw._render_raw_track(host_song, state_track, 120.0, bar_s, timeline_frames, 0, timeline_frames,
                                             vst_host_mode="in-process")
    with _hosted_env(stub_dir):
        state_hosted = daw._render_raw_track(host_song, state_track, 120.0, bar_s, timeline_frames, 0, timeline_frames,
                                             vst_host_mode="process", vst_host_timeout=20.0)
    octave = _expected_raw(duration_s, note=81)
    assert float(np.max(np.abs(state_inproc - octave))) < 1e-7, "in-process render ignored the saved sound"
    assert float(np.max(np.abs(state_hosted - octave))) < 1e-7, "hosted render ignored the saved sound"
    assert daw._track_cache_key(host_song, state_track, 120.0, timeline_frames) != daw._track_cache_key(
        host_song, song_track, 120.0, timeline_frames), "a saved sound must not reuse the default stem"

    blob = base64.b64decode(captured["data"])
    garbage = b"VST3" + bytes(60)
    bad_states = {
        "checksum": {**captured, "data": base64.b64encode(blob.replace(b"octave", b"octavE")).decode()},
        "vstpreset": {**captured, "data": base64.b64encode(garbage).decode(), "bytes": len(garbage),
                      "sha256": hashlib.sha256(garbage).hexdigest()},
        "exactly": {**captured, "extra": 1},
        "invalid folded params": {**captured, "params": {"level": [1]}},
        "format": {**captured, "version": 2},
        "different VST3 class than its data": {**captured, "class_id": "0" * 32},
        "1 to": {**captured, "bytes": plugin_paths.MAX_STATE_BYTES + 1},
    }
    for expect, bad in bad_states.items():
        try:
            plugin_paths.checked_engine({**song_track["engine"], "state": bad})
        except ValueError as exc:
            assert expect in str(exc), (expect, str(exc))
        else:
            raise AssertionError(f"accepted a bad saved sound ({expect})")
    try:
        plugin_paths.checked_engine({"type": "synth", "name": "sine", "state": captured})
    except ValueError as exc:
        assert "Only a VST3" in str(exc)
    else:
        raise AssertionError("accepted a saved sound on a non-VST3 engine")

    other_plugin = tmp_path / "other.vst3"
    other_plugin.write_bytes(b"another stub")
    refusals = {
        "belongs to VST3 class": dict(song_track, engine={**state_track["engine"], "path": str(other_plugin)}),
    }
    for expect, bad_track in refusals.items():
        with _fake_in_process(fake_module):
            try:
                daw._render_raw_track(host_song, bad_track, 120.0, bar_s, timeline_frames, 0, timeline_frames,
                                      vst_host_mode="in-process")
            except vst_host.PluginStateError as exc:
                assert expect in str(exc), str(exc)
            else:
                raise AssertionError(f"in-process render accepted: {expect}")
        with _hosted_env(stub_dir):
            try:
                vst_host.run_vst3_track(bad_track["engine"], msgs, duration_s, timeout=20.0)
            except vst_host.VstHostError as exc:
                assert "refused the track" in str(exc) and expect in str(exc), str(exc)
            else:
                raise AssertionError(f"hosted render accepted: {expect}")


    # Forget checks the params it would restore in the hosted child and writes nothing when one does not fit.
    forget_song = _make_song(tmp_path, "ForgetSong", "Forget Song", fake_plugin, {})
    folded_state = plugin_paths.make_state(probe.preset_data, {"name": "fake"}, {"gain_db": -6.0, "retired": 1.0})
    project.update_track(forget_song, "plug", engine={"type": "vst3", "path": str(fake_plugin), "params": {}, "state": folded_state})
    unchanged = (forget_song / "song.json").read_bytes()
    with _hosted_env(stub_dir):
        try:
            vst_host.forget_sound(forget_song, "plug", timeout=20.0)
        except vst_host.PluginStateError as exc:
            assert "retired (the plug-in has no parameter with this name)" in str(exc) and "gain_db" not in str(exc), str(exc)
        else:
            raise AssertionError("forget restored a param the plug-in does not have")
        assert (forget_song / "song.json").read_bytes() == unchanged
        assert vst_host.forget_sound(forget_song, "plug", drop_invalid=True, timeout=20.0) == ["retired"]
    forgotten = project.load_song(forget_song)["tracks"]["plug"]["engine"]
    assert "state" not in forgotten and forgotten["params"] == {"gain_db": -6.0}, forgotten

    # A second capture keeps the params the first one folded in, so forgetting still restores them.
    preset_file = tmp_path / "race.vstpreset"
    preset_file.write_bytes(probe.preset_data)
    project.update_track(forget_song, "plug", engine={"type": "vst3", "path": str(fake_plugin), "params": {"gain_db": -6.0}})
    plain_preset = tmp_path / "plain.vstpreset"
    plain_preset.write_bytes(fake_module.load_plugin(str(fake_plugin)).preset_data)
    with _hosted_env(stub_dir):
        for _ in range(2):
            vst_host.capture_sound(forget_song, "plug", preset=plain_preset, timeout=20.0)
        assert vst_host.forget_sound(forget_song, "plug", timeout=20.0) == []
    forgotten = project.load_song(forget_song)["tracks"]["plug"]["engine"]
    assert "state" not in forgotten and forgotten["params"] == {"gain_db": -6.0}, forgotten

    # An edit made while the plug-in child runs wins: neither command saves its stale engine over it.
    saved = {**forgotten, "params": {}, "state": plugin_paths.make_state(
        probe.preset_data, {"name": "fake"}, {"gain_db": -6.0})}
    real_child = vst_host._run_child

    def edited_meanwhile(*args, **kwargs):
        real_child(*args, **kwargs)
        engine = project.load_song(forget_song)["tracks"]["plug"]["engine"]
        project.update_track(forget_song, "plug", engine={**engine, "params": {"gain_db": -3.0}})

    for command in (lambda: vst_host.forget_sound(forget_song, "plug", timeout=20.0),
                    lambda: vst_host.capture_sound(forget_song, "plug", preset=preset_file, timeout=20.0)):
        project.update_track(forget_song, "plug", engine=saved)
        with _hosted_env(stub_dir), patch.object(vst_host, "_run_child", edited_meanwhile):
            try:
                command()
            except ValueError as exc:
                assert "changed while" in str(exc), str(exc)
            else:
                raise AssertionError("a stale plug-in result replaced a newer edit")
        assert project.load_song(forget_song)["tracks"]["plug"]["engine"]["params"] == {"gain_db": -3.0}

    # A param name the plug-in lacks is ignored, as the public engine ignores it, and the render says which.
    typo_song = _make_song(tmp_path, "TypoSong", "Typo Song", fake_plugin, {"gain_db": -6.0, "gain_dB": -30.0})
    for mode in ("in-process", "process"):
        for label, final, cache in (("full", True, False), ("preview", False, False),
                                    ("cold", True, True), ("cached", True, True)):
            with (_hosted_env(stub_dir) if mode == "process" else _fake_in_process(fake_module)):
                receipt = daw.render_song(typo_song, tag=f"{mode}-{label}", final=final, use_cache=cache,
                                          encode_flac=False, measure_loudness=False, vst_host_mode=mode)
            assert not receipt.get("track_errors") and not receipt["partial"], (mode, label, receipt)
            assert receipt["track_stats"]["plug"]["peak_dbfs"] > -30.0, (mode, label, receipt["track_stats"])
            ignored = [w for w in receipt["warnings"] if "gain_dB" in w]
            assert len(ignored) == 1 and "fake" in ignored[0], (mode, label, receipt["warnings"])
            assert receipt["truncation_accepted"] is True, (mode, label)
        assert "plug" in receipt["cached_tracks"], receipt["cached_tracks"]

print("PASS vst_host")


# ----------------------------------------------------------------------
# Native VST3 sound recall with a real plug-in (opt-in: needs g++ and DPF)
# ----------------------------------------------------------------------
# PAWMUSIC_TEST_DPF=<DPF checkout at the sources.json commit> builds a small
# synth whose timbre lives only in its saved state, then drives the user path:
# capture a .vstpreset into a song, render in fresh processes, refuse damaged,
# altered or foreign states and unknown params, and leave other songs alone.
# PAWMUSIC_TEST_EVIDENCE=<folder> keeps the rendered stems for listening.

FIXTURE_INFO_H = r'''#ifndef DISTRHO_PLUGIN_INFO_H_INCLUDED
#define DISTRHO_PLUGIN_INFO_H_INCLUDED
#ifndef PAWM_FIXTURE_NAME
#define PAWM_FIXTURE_NAME "PawStateTone"
#endif
#ifndef PAWM_FIXTURE_UID
#define PAWM_FIXTURE_UID pSt1
#endif
#define DISTRHO_PLUGIN_BRAND   "PawMusic Test"
#define DISTRHO_PLUGIN_NAME    PAWM_FIXTURE_NAME
#define DISTRHO_PLUGIN_URI     "urn:pawmusic:test:statetone"
#define DISTRHO_PLUGIN_CLAP_ID "test.pawmusic.statetone"
#define DISTRHO_PLUGIN_BRAND_ID  PwTs
#define DISTRHO_PLUGIN_UNIQUE_ID PAWM_FIXTURE_UID
#define DISTRHO_PLUGIN_HAS_UI 0
#define DISTRHO_PLUGIN_IS_RT_SAFE 1
#define DISTRHO_PLUGIN_IS_SYNTH 1
#define DISTRHO_PLUGIN_NUM_INPUTS 0
#define DISTRHO_PLUGIN_NUM_OUTPUTS 2
#define DISTRHO_PLUGIN_WANT_MIDI_INPUT 1
#define DISTRHO_PLUGIN_WANT_STATE 1
#define DISTRHO_PLUGIN_WANT_FULL_STATE 1
#endif
'''

FIXTURE_CPP = r'''// Test fixture: a synth whose timbre lives only in its saved state ("patch"),
// with a single automatable parameter ("level").
#include "DistrhoPlugin.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

START_NAMESPACE_DISTRHO

static constexpr int kHarmonics = 8;
static constexpr int kVoices = 8;
static const char* const kDefaultPatch = "1 0 0 0 0 0 0 0";
#ifndef PAWM_PARAM_NAME
#define PAWM_PARAM_NAME "Level"
#define PAWM_PARAM_SYMBOL "level"
#endif
#ifndef PAWM_LEVEL_MAX
#define PAWM_LEVEL_MAX 1.0f
#endif

class PawStateTone : public Plugin
{
public:
    PawStateTone() : Plugin(1, 0, 1)
    {
        parsePatch(kDefaultPatch);
        std::memset(fVoices, 0, sizeof(fVoices));
    }

protected:
    const char* getLabel() const override { return "PawStateTone"; }
    const char* getDescription() const override { return "Timbre held in plug-in state only."; }
    const char* getMaker() const override { return "PawMusic Test"; }
    const char* getLicense() const override { return "MIT"; }
    uint32_t getVersion() const override { return d_version(1, 0, 0); }

    void initParameter(uint32_t, Parameter& p) override
    {
        p.hints = kParameterIsAutomatable;
        p.name = PAWM_PARAM_NAME;
        p.symbol = PAWM_PARAM_SYMBOL;
        p.ranges.min = 0.0f;
        p.ranges.max = PAWM_LEVEL_MAX;
        p.ranges.def = 0.5f;
    }
    float getParameterValue(uint32_t) const override { return fLevel; }
    void setParameterValue(uint32_t, float v) override { fLevel = v; }

    void initState(uint32_t, State& s) override
    {
        s.key = "patch";
        s.defaultValue = kDefaultPatch;
        s.label = "Patch";
    }
    String getState(const char* key) const override
    {
        return std::strcmp(key, "patch") == 0 ? fPatch : String();
    }
    void setState(const char* key, const char* value) override
    {
        if (std::strcmp(key, "patch") == 0)
            parsePatch(value);
    }

    void activate() override { std::memset(fVoices, 0, sizeof(fVoices)); }

    void run(const float**, float** outputs, uint32_t frames, const MidiEvent* events, uint32_t eventCount) override
    {
        const double sr = getSampleRate();
        uint32_t ev = 0;
        for (uint32_t i = 0; i < frames; ++i)
        {
            for (; ev < eventCount && events[ev].frame <= i; ++ev)
                handle(events[ev]);
            float l = 0.0f, r = 0.0f;
            for (int v = 0; v < kVoices; ++v)
            {
                Voice& vo = fVoices[v];
                if (vo.env <= 0.0f && !vo.held)
                    continue;
                vo.env += vo.held ? 1.0f / (0.002f * (float)sr) : -1.0f / (0.05f * (float)sr);
                if (vo.env > 1.0f) vo.env = 1.0f;
                if (vo.env < 0.0f) { vo.env = 0.0f; continue; }
                double s = 0.0, sr2 = 0.0;
                for (int h = 0; h < kHarmonics; ++h)
                {
                    const double a = std::sin(2.0 * M_PI * (h + 1) * vo.phase);
                    s += fHarm[h] * a;
                    sr2 += fHarm[h] * ((h & 1) ? -a : a);
                }
                vo.phase += vo.freq / sr;
                vo.phase -= std::floor(vo.phase);
                l += (float)(s * vo.env * vo.vel);
                r += (float)(sr2 * vo.env * vo.vel);
            }
            outputs[0][i] = 0.25f * fLevel * l;
            outputs[1][i] = 0.25f * fLevel * r;
        }
    }

private:
    struct Voice { int note; bool held; float env; float vel; double freq; double phase; };
    Voice fVoices[kVoices];
    float fHarm[kHarmonics] = {};
    float fLevel = 0.5f;
    String fPatch;

    void parsePatch(const char* text)
    {
        float h[kHarmonics] = {};
        const char* p = text;
        for (int i = 0; i < kHarmonics && p && *p; ++i)
        {
            char* end = nullptr;
            const float v = std::strtof(p, &end);
            if (end == p) break;
            h[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            p = end;
        }
        std::memcpy(fHarm, h, sizeof(h));
        fPatch = text;
    }

    void handle(const MidiEvent& e)
    {
        if (e.size != 3) return;
        const uint8_t st = e.data[0] & 0xF0;
        const uint8_t note = e.data[1], vel = e.data[2];
        if (st == 0x90 && vel > 0)
        {
            int slot = 0;
            for (int v = 0; v < kVoices; ++v)
                if (!fVoices[v].held && fVoices[v].env <= 0.0f) { slot = v; break; }
            Voice& vo = fVoices[slot];
            vo.note = note; vo.held = true; vo.env = 0.0f; vo.vel = vel / 127.0f; vo.phase = 0.0;
            vo.freq = 440.0 * std::pow(2.0, (note - 69) / 12.0);
        }
        else if (st == 0x80 || (st == 0x90 && vel == 0))
        {
            for (int v = 0; v < kVoices; ++v)
                if (fVoices[v].held && fVoices[v].note == note) fVoices[v].held = false;
        }
    }

    DISTRHO_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(PawStateTone)
};

Plugin* createPlugin() { return new PawStateTone(); }

END_NAMESPACE_DISTRHO
'''

FIXTURE_MAKEFILE = 'NAME ?= pawm_statetone\nFILES_DSP = PawStateTone.cpp\ninclude $(DPF_PATH)/Makefile.plugins.mk\nTARGETS += vst3\nall: $(TARGETS)\n'


def _build_fixture(dpf: Path, work: Path, out: Path, name: str, uid: str, label: str, extra: str = "") -> Path:
    src = work / "src"
    src.mkdir(parents=True, exist_ok=True)
    (src / "DistrhoPluginInfo.h").write_text(FIXTURE_INFO_H, encoding="utf-8")
    (src / "PawStateTone.cpp").write_text(FIXTURE_CPP, encoding="utf-8")
    (src / "Makefile").write_text(FIXTURE_MAKEFILE, encoding="utf-8")
    cp = sp.run(
        ["make", "-s", f"DPF_PATH={dpf}", f"NAME={name}", f"DPF_TARGET_DIR={out}", f"DPF_BUILD_DIR={work / ('build-' + name)}",
         f"CXXFLAGS=-DPAWM_FIXTURE_UID={uid} -DPAWM_FIXTURE_NAME=\\\"{label}\\\" {extra}"],
        cwd=src, capture_output=True, text=True,
    )
    assert cp.returncode == 0, cp.stderr[-2000:]
    bundle = out / f"{name}.vst3"
    assert (bundle / "Contents").is_dir(), bundle
    return bundle


def _vstpreset(class_id: str, chunks: dict) -> bytes:
    import struct

    body = b"".join(chunks.values())
    entries, offset = b"", 48
    for cid, data in chunks.items():
        entries += cid + struct.pack("<qq", offset, len(data))
        offset += len(data)
    head = b"VST3" + struct.pack("<i", 1) + class_id.encode("ascii") + struct.pack("<q", 48 + len(body))
    return head + body + b"List" + struct.pack("<i", len(chunks)) + entries


def _cli(env, *args):
    cp = sp.run([sys.executable, "-B", *map(str, args)], env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace")
    return cp


def _stem(song: Path, tag: str, name: str) -> np.ndarray:
    data, rate = sf.read(str(song / "renders" / tag / "stems" / f"{name}.wav"), always_2d=True, dtype="float32")
    assert rate == S
    return data


def _harmonic_ratio(stem: np.ndarray, freq: float) -> float:
    window = stem[S // 10: S // 10 + S // 4, 0].astype(np.float64)
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window))))
    hz = np.fft.rfftfreq(len(window), 1.0 / S)
    at = lambda f: spectrum[int(np.argmin(np.abs(hz - f)))]
    return float(at(2 * freq) / max(at(freq), 1e-12))


FX_INFO_H = r"""#ifndef DISTRHO_PLUGIN_INFO_H_INCLUDED
#define DISTRHO_PLUGIN_INFO_H_INCLUDED
#define DISTRHO_PLUGIN_BRAND   "PawMusic Test"
#define DISTRHO_PLUGIN_NAME    "PawGainFx"
#define DISTRHO_PLUGIN_URI     "urn:pawmusic:test:gainfx"
#define DISTRHO_PLUGIN_CLAP_ID "test.pawmusic.gainfx"
#define DISTRHO_PLUGIN_BRAND_ID  PwTs
#define DISTRHO_PLUGIN_UNIQUE_ID pGfx
#define DISTRHO_PLUGIN_HAS_UI 0
#define DISTRHO_PLUGIN_IS_RT_SAFE 1
#define DISTRHO_PLUGIN_NUM_INPUTS 2
#define DISTRHO_PLUGIN_NUM_OUTPUTS 2
#endif
"""

FX_CPP = r"""// Test fixture: a stereo effect with a fixed gain chosen at build time.
#include "DistrhoPlugin.hpp"
#ifndef PAWM_GAIN
#define PAWM_GAIN 0.5f
#endif
START_NAMESPACE_DISTRHO
class PawGainFx : public Plugin
{
public:
    PawGainFx() : Plugin(0, 0, 0) {}
protected:
    const char* getLabel() const override { return "PawGainFx"; }
    const char* getMaker() const override { return "PawMusic Test"; }
    const char* getLicense() const override { return "MIT"; }
    uint32_t getVersion() const override { return d_version(1, 0, 0); }
    void run(const float** in, float** out, uint32_t frames) override
    {
        for (uint32_t c = 0; c < 2; ++c)
            for (uint32_t i = 0; i < frames; ++i)
                out[c][i] = in[c][i] * PAWM_GAIN;
    }
    DISTRHO_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(PawGainFx)
};
Plugin* createPlugin() { return new PawGainFx(); }
END_NAMESPACE_DISTRHO
"""


def _build_fx(dpf: Path, work: Path, out: Path, gain: str) -> Path:
    src = work / "fx-src"
    src.mkdir(parents=True, exist_ok=True)
    (src / "DistrhoPluginInfo.h").write_text(FX_INFO_H, encoding="utf-8")
    (src / "PawStateTone.cpp").write_text(FX_CPP, encoding="utf-8")
    (src / "Makefile").write_text(FIXTURE_MAKEFILE, encoding="utf-8")
    shutil.rmtree(work / "fx-build", ignore_errors=True)
    cp = sp.run(["make", "-s", f"DPF_PATH={dpf}", "NAME=pawm_gainfx", f"DPF_TARGET_DIR={out}",
                 f"DPF_BUILD_DIR={work / 'fx-build'}", f"CXXFLAGS=-DPAWM_GAIN={gain}f"],
                cwd=src, capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr[-2000:]
    return out / "pawm_gainfx.vst3"


def _native_bundle_fx(dpf: Path, base: Path, plugins: Path, env: dict) -> None:
    """A trusted VST3 bundle effect renders on the track FX path, and a rebuilt module is never served stale."""
    import plugin_paths

    fx = _build_fx(dpf, base / "fx-gain", plugins, "0.5")
    song = base / "FxSong"
    project.init_song(song, name="FxSong", bpm=120.0, key="C", bars=1)
    midi_ops.from_json({"bpm": 120, "notes": [{"beat": 0.0, "dur": 2.0, "pitch": 57, "vel": 100}]}, song / "midi/lead.mid")
    with _environment(PAWMUSIC_TRUSTED_PLUGIN_DIRS=json.dumps([str(plugins)])):
        project.add_track(song, "dry", "midi", "midi/lead.mid", engine={"type": "synth", "name": "sine", "preset": None, "params": {}})
        project.add_track(song, "wet", "midi", "midi/lead.mid", engine={"type": "synth", "name": "sine", "preset": None, "params": {}})
    data = project.load_song(song)
    data["tracks"]["wet"]["fx"] = [{"vst_path": str(fx)}]
    data["master"]["ceiling_db"] = None
    project.save_song(song, data)

    def render(tag: str, mode: str, cache: bool) -> tuple[np.ndarray, np.ndarray]:
        cp = _cli(env, ROOT / "Tools" / "daw.py", "render", song, "--tag", tag, "--no-flac", "--no-loudness",
                  "--vst-host", mode, *([] if cache else ["--no-cache"]))
        receipt = json.loads((song / "renders" / tag / "render_receipt.json").read_text(encoding="utf-8"))
        assert cp.returncode == 0 and receipt.get("track_errors", {}) == {}, (tag, cp.stderr[-1500:], receipt.get("track_errors"))
        return _stem(song, tag, "dry"), _stem(song, tag, "wet")

    for mode in ("process", "in-process"):
        dry, wet = render(f"fx-{mode}", mode, cache=False)
        assert float(np.max(np.abs(dry))) > 0.05
        assert float(np.max(np.abs(wet - 0.5 * dry))) < 1e-6, (mode, float(np.max(np.abs(wet - 0.5 * dry))))
    before = plugin_paths.plugin_sha256(fx)
    dry, wet = render("fx-cache-a", "process", cache=True)
    assert float(np.max(np.abs(wet - 0.5 * dry))) < 1e-6
    _build_fx(dpf, base / "fx-gain", plugins, "0.25")
    assert plugin_paths.plugin_sha256(fx) != before, "rebuilt module hashes the same"
    dry, wet = render("fx-cache-b", "process", cache=True)
    assert float(np.max(np.abs(wet - 0.25 * dry))) < 1e-6, "cached stem outlived a changed plug-in module"


def _native_recall() -> None:
    dpf = os.environ.get("PAWMUSIC_TEST_DPF")
    if not dpf:
        print("SKIP native VST3 recall: set PAWMUSIC_TEST_DPF to a DPF checkout to run it")
        return
    import base64
    import plugin_host
    import plugin_paths

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        plugins = base / "plugins"
        plugins.mkdir()
        tone = _build_fixture(Path(dpf), base / "fx-a", plugins, "pawm_statetone", "pSt1", "PawStateTone")
        other = _build_fixture(Path(dpf), base / "fx-b", plugins, "pawm_statetone_other", "pSt2", "PawStateToneOther")
        env = dict(os.environ, PAWMUSIC_TRUSTED_PLUGIN_DIRS=json.dumps([str(plugins)]))
        env.pop("PAWMUSIC_VST_HOST", None)
        keep = Path(os.environ["PAWMUSIC_TEST_EVIDENCE"]) if os.environ.get("PAWMUSIC_TEST_EVIDENCE") else None
        _native_bundle_fx(Path(dpf), base, plugins, env)
        print("PASS native VST3 bundle effect")

        # The plug-in's own preset, with a different patch: the sound a user saved elsewhere.
        probe = plugin_host.load_plugin(str(tone))
        assert "patch" not in probe.parameters and "level" in probe.parameters
        class_id, chunks = plugin_paths.parse_vstpreset(probe.preset_data)
        default_patch = b"patch\x001 0 0 0 0 0 0 0\x00"
        assert default_patch in chunks[b"Comp"], chunks[b"Comp"][:120]
        chunks[b"Comp"] = chunks[b"Comp"].replace(default_patch, b"patch\x000.3 0.9 0 0.5 0 0.3 0 0.2\x00")
        preset = base / "Glass Organ.vstpreset"
        preset.write_bytes(_vstpreset(class_id, chunks))
        del probe

        def make_song(folder: str, engine: dict) -> Path:
            song = base / folder
            project.init_song(song, name=folder, bpm=120.0, key="C", bars=1)
            midi_ops.from_json({"bpm": 120, "notes": [{"beat": 0.0, "dur": 2.0, "pitch": 57, "vel": 100}]}, song / "midi/lead.mid")
            midi_ops.from_json({"bpm": 120, "notes": [{"beat": 0.5, "dur": 1.0, "pitch": 64, "vel": 90}]}, song / "midi/bed.mid")
            with _environment(PAWMUSIC_TRUSTED_PLUGIN_DIRS=json.dumps([str(plugins)])):
                project.add_track(song, "lead", "midi", "midi/lead.mid", engine=engine)
                project.add_track(song, "bed", "midi", "midi/bed.mid",
                                  engine={"type": "synth", "name": "sine", "preset": None, "params": {}})
            data = project.load_song(song)
            data["master"]["ceiling_db"] = None
            data["master"]["tail_pad_s"] = 0.5
            project.save_song(song, data)
            return song

        def render(song: Path, tag: str, mode: str = "process", cache: bool = False) -> dict:
            args = [ROOT / "Tools" / "daw.py", "render", song, "--tag", tag, "--no-flac", "--no-loudness", "--vst-host", mode]
            cp = _cli(env, *args, *([] if cache else ["--no-cache"]))
            receipt = song / "renders" / tag / "render_receipt.json"
            assert receipt.is_file(), (cp.returncode, cp.stderr[-2000:])
            return json.loads(receipt.read_text(encoding="utf-8"))

        engine = {"type": "vst3", "path": str(tone), "params": {"level": 0.8}}
        song = make_song("Recall", engine)
        bystander = make_song("Bystander", dict(engine))
        before_bystander = render(bystander, "before")
        default = render(song, "default")
        assert default["track_errors"] == {}, default["track_errors"]
        default_lead = _stem(song, "default", "lead")

        # 1. Capture the sound through the isolated host, then reopen the song in fresh processes.
        cp = _cli(env, ROOT / "Tools" / "vst_host.py", "capture", song, "lead", "--preset", preset)
        assert cp.returncode == 0, cp.stdout + cp.stderr[-2000:]
        summary = json.loads(cp.stdout.strip().splitlines()[-1])
        assert summary["ok"] and summary["class_id"] == class_id and summary["plugin"]["name"] == "PawStateTone", summary
        saved = project.load_song(song)["tracks"]["lead"]["engine"]
        assert summary["params_folded_into_state"] == ["level"], summary
        assert saved["params"] == {} and saved["state"]["sha256"] == summary["sha256"]
        recalled = render(song, "recalled")
        again = render(song, "recalled-again")
        inproc = render(song, "recalled-inproc", mode="in-process")
        for receipt in (recalled, again):
            assert receipt["track_errors"] == {}, receipt["track_errors"]
        lead = _stem(song, "recalled", "lead")
        assert lead.shape == default_lead.shape
        assert float(np.sqrt(np.mean(lead ** 2))) > 0.01, "recalled sound is silent"
        assert float(np.max(np.abs(lead - default_lead))) > 0.05, "recalled sound equals the default sound"
        onset = lambda x: int(np.flatnonzero(np.any(x != 0.0, axis=1))[0])
        assert onset(lead) == onset(default_lead), (onset(lead), onset(default_lead))
        assert _harmonic_ratio(default_lead, 220.0) < 0.01, _harmonic_ratio(default_lead, 220.0)
        assert 2.0 < _harmonic_ratio(lead, 220.0) < 4.0, _harmonic_ratio(lead, 220.0)
        assert np.array_equal(lead, _stem(song, "recalled-again", "lead")), "fresh-process recall is not exact"
        assert np.array_equal(lead, _stem(song, "recalled-inproc", "lead")), "in-process recall differs"
        assert np.array_equal(_stem(song, "recalled", "bed"), _stem(song, "default", "bed"))
        if keep:
            keep.mkdir(parents=True, exist_ok=True)
            for tag in ("default", "recalled", "recalled-again", "recalled-inproc"):
                shutil.copyfile(song / "renders" / tag / "stems" / "lead.wav", keep / f"lead-{tag}.wav")

        # 2. A cached render follows the saved sound instead of replaying a stale stem.
        render(song, "cached-a", cache=True)
        assert np.array_equal(_stem(song, "cached-a", "lead"), lead)
        exported = base / "export.vstpreset"
        cp = _cli(env, ROOT / "Tools" / "vst_host.py", "export-state", song, "lead", exported)
        assert cp.returncode == 0 and plugin_paths.parse_vstpreset(exported.read_bytes())[0] == class_id, cp.stdout
        cp = _cli(env, ROOT / "Tools" / "vst_host.py", "forget-state", song, "lead")
        assert cp.returncode == 0 and "state" not in project.load_song(song)["tracks"]["lead"]["engine"], cp.stdout
        assert project.load_song(song)["tracks"]["lead"]["engine"]["params"] == {"level": 0.8}, "forgetting lost params"
        render(song, "cached-b", cache=True)
        assert np.array_equal(_stem(song, "cached-b", "lead"), default_lead), "stale recalled stem after forgetting"
        cp = _cli(env, ROOT / "Tools" / "vst_host.py", "capture", song, "lead", "--preset", exported)
        assert cp.returncode == 0, cp.stdout
        render(song, "cached-c", cache=True)
        assert np.array_equal(_stem(song, "cached-c", "lead"), lead), "re-captured sound differs"

        # 3. Altered, damaged, foreign and misnamed configurations are refused before the plug-in plays.
        good = project.load_song(song)["tracks"]["lead"]["engine"]
        raw = base64.b64decode(good["state"]["data"])
        flipped = bytearray(raw)
        flipped[raw.index(b"0.9") + 2] = ord("1")
        garbage = b"VST3" + bytes(60)
        cases = {
            "altered": ({**good, "state": {**good["state"], "data": base64.b64encode(bytes(flipped)).decode()}}, "checksum"),
            "damaged": ({**good, "state": {**good["state"], "data": base64.b64encode(garbage).decode(), "bytes": len(garbage),
                                           "sha256": hashlib.sha256(garbage).hexdigest()}}, "vstpreset"),
            "foreign": ({**good, "path": str(other)}, "belongs to VST3 class"),
        }
        for case, (bad, expect) in cases.items():
            data = project.load_song(song)
            data["tracks"]["lead"]["engine"] = bad
            project.save_song(song, data)
            for mode in ("process", "in-process"):
                cp = _cli(env, ROOT / "Tools" / "daw.py", "render", song, "--tag", f"{case}-{mode}", "--no-cache",
                          "--no-flac", "--no-loudness", "--vst-host", mode)
                receipt = song / "renders" / f"{case}-{mode}" / "render_receipt.json"
                if receipt.is_file():
                    errors = json.loads(receipt.read_text(encoding="utf-8"))["track_errors"]
                    assert expect in errors.get("lead", ""), (case, mode, errors)
                    assert np.array_equal(_stem(song, f"{case}-{mode}", "bed"), _stem(song, "default", "bed"))
                    assert not (song / "renders" / f"{case}-{mode}" / "stems" / "lead.wav").exists()
                else:
                    assert cp.returncode != 0 and expect in cp.stderr, (case, mode, cp.returncode, cp.stderr[-1500:])
        data = project.load_song(song)
        data["tracks"]["lead"]["engine"] = {**good, "params": {"levle": 0.8}}
        project.save_song(song, data)
        for mode in ("process", "in-process"):
            receipt = render(song, f"misnamed-{mode}", mode=mode)
            assert not receipt.get("track_errors") and any("levle" in w for w in receipt["warnings"]), receipt
        # Export needs only the saved bytes; forget removes a damaged state.
        data = project.load_song(song)
        data["tracks"]["lead"]["engine"] = {**good, "path": str(plugins / "uninstalled.vst3")}
        project.save_song(song, data)
        moved = base / "moved.vstpreset"
        cp = _cli(env, ROOT / "Tools" / "vst_host.py", "export-state", song, "lead", moved)
        assert cp.returncode == 0 and moved.read_bytes() == raw, cp.stdout
        data["tracks"]["lead"]["engine"] = cases["altered"][0]
        project.save_song(song, data)
        cp = _cli(env, ROOT / "Tools" / "vst_host.py", "forget-state", song, "lead")
        assert cp.returncode == 0 and "state" not in project.load_song(song)["tracks"]["lead"]["engine"], cp.stdout
        assert project.load_song(song)["tracks"]["lead"]["engine"]["params"] == {"level": 0.8}
        # A damaged state's folded params never reach the live track; valid values and explicit overrides survive.
        damaged = {**good, "params": {}, "state": {**good["state"], "params": {"level": 0.8, "junk": {"x": 1}, "gain": [1]}}}
        for engine_params, folded_level in (({}, 0.8), ({"level": 0.8}, [1])):
            data = project.load_song(song)
            data["tracks"]["lead"]["engine"] = {**damaged, "params": engine_params,
                                                "state": {**damaged["state"], "params": {**damaged["state"]["params"], "level": folded_level}}}
            project.save_song(song, data)
            unchanged = (song / "song.json").read_bytes()
            cp = _cli(env, ROOT / "Tools" / "vst_host.py", "forget-state", song, "lead")
            assert cp.returncode == 1 and "--drop-invalid" in cp.stdout and "junk" in cp.stdout, cp.stdout
            assert (song / "song.json").read_bytes() == unchanged, "a refused forget wrote the song"
            cp = _cli(env, ROOT / "Tools" / "vst_host.py", "forget-state", song, "lead", "--drop-invalid")
            result = json.loads(cp.stdout.strip().splitlines()[-1])
            assert cp.returncode == 0 and set(result["dropped_invalid_params"]) == {"gain", "junk"}, cp.stdout
            saved = project.load_song(song)["tracks"]["lead"]["engine"]
            assert "state" not in saved and saved["params"] == {"level": 0.8}, saved
            render(song, "after-damaged-forget")
            assert np.array_equal(_stem(song, "after-damaged-forget", "lead"), default_lead)
        # A refused forget writes nothing.
        data = project.load_song(song)
        data["tracks"]["lead"]["engine"] = {**damaged, "path": str(base / "untrusted" / "x.vst3")}
        project.save_song(song, data)
        before = (song / "song.json").read_bytes()
        cp = _cli(env, ROOT / "Tools" / "vst_host.py", "forget-state", song, "lead")
        assert cp.returncode == 1 and (song / "song.json").read_bytes() == before, cp.stdout
        data = project.load_song(song)
        data["tracks"]["lead"]["engine"] = good
        project.save_song(song, data)

        # 4. A song that never captured a sound renders exactly as before.
        after_bystander = render(bystander, "after")
        assert after_bystander["track_errors"] == before_bystander["track_errors"] == {}
        assert np.array_equal(_stem(bystander, "after", "lead"), _stem(bystander, "before", "lead"))
        assert np.array_equal(_stem(bystander, "after", "lead"), default_lead)

        # 5. A plug-in update that renames a param: the saved sound still plays, and forget refuses to
        #    restore the retired name until asked to drop it, so a playable track never becomes broken.
        renamed = _build_fixture(Path(dpf), base / "fx-r1", plugins, "pawm_statetone_upd", "pSt3", "PawStateToneUpd")
        update = make_song("Update", {"type": "vst3", "path": str(renamed), "params": {"level": 0.8}})
        probe = plugin_host.load_plugin(str(renamed))
        upd_class, upd_chunks = plugin_paths.parse_vstpreset(probe.preset_data)
        del probe
        upd_chunks[b"Comp"] = upd_chunks[b"Comp"].replace(default_patch, b"patch\x000.3 0.9 0 0.5 0 0.3 0 0.2\x00")
        upd_preset = base / "update.vstpreset"
        upd_preset.write_bytes(_vstpreset(upd_class, upd_chunks))
        cp = _cli(env, ROOT / "Tools" / "vst_host.py", "capture", update, "lead", "--preset", upd_preset)
        assert cp.returncode == 0, cp.stdout
        _build_fixture(Path(dpf), base / "fx-r2", plugins, "pawm_statetone_upd", "pSt3", "PawStateToneUpd",
                       '-DPAWM_PARAM_NAME=\\"Volume\\" -DPAWM_PARAM_SYMBOL=\\"volume\\"')
        playing = render(update, "updated")
        assert playing["track_errors"] == {} and float(np.max(np.abs(_stem(update, "updated", "lead")))) > 0.01
        unchanged = (update / "song.json").read_bytes()
        cp = _cli(env, ROOT / "Tools" / "vst_host.py", "forget-state", update, "lead")
        assert cp.returncode == 1 and "level (the plug-in has no parameter with this name)" in cp.stdout, cp.stdout
        assert (update / "song.json").read_bytes() == unchanged, "a refused forget wrote the song"
        assert render(update, "still-playing")["track_errors"] == {}
        assert np.array_equal(_stem(update, "still-playing", "lead"), _stem(update, "updated", "lead"))
        cp = _cli(env, ROOT / "Tools" / "vst_host.py", "forget-state", update, "lead", "--drop-invalid")
        assert cp.returncode == 0 and json.loads(cp.stdout.strip().splitlines()[-1])["dropped_invalid_params"] == ["level"], cp.stdout
        assert project.load_song(update)["tracks"]["lead"]["engine"]["params"] == {}
        assert render(update, "forgotten")["track_errors"] == {}
    print("PASS native VST3 recall")


_native_recall()
