"""Verification for the out-of-process VST3 host (Tools/vst_host.py, Tools/daw.py).

No VST3 runtime is installed in this checkout: the tests use a stub pedalboard
module on PYTHONPATH for the child process and the same stub injected into
daw.pedalboard.load_plugin for in-process comparisons.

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
import subprocess as sp
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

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
import os
import time
from pathlib import Path

import numpy as np


class _Plugin:
    def __init__(self, path):
        self.path = str(path)
        self.parameters = {"gain_db": 0.0, "tail_frames": 0.0, "mono": 0.0}
        self.gain_db = 0.0
        self.tail_frames = 0.0
        self.mono = 0.0

    def __call__(self, msgs, duration=0.0, sample_rate=48000, num_channels=2, buffer_size=64, reset=True):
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
        n = max(0, int(round(float(duration) * int(sample_rate))) + int(getattr(self, "tail_frames", 0.0) or 0.0))
        t = np.arange(n, dtype=np.float32) / np.float32(sample_rate)
        scale = np.float32(0.2 * (10.0 ** (float(getattr(self, "gain_db", 0.0)) / 20.0)))
        two_pi = np.float32(2.0 * np.pi)
        left = scale * np.sin(two_pi * np.float32(freq) * t)
        right = scale * np.sin(two_pi * np.float32(freq * 1.5) * t)
        if getattr(self, "mono", 0.0):
            return np.asarray(left[None, :], dtype=np.float32)
        return np.asarray(np.stack([left, right], axis=0), dtype=np.float32)


def load_plugin(path):
    if "unloadable" in str(path).lower():
        raise RuntimeError("fake plug-in failed to load")
    return _Plugin(path)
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


@contextmanager
def _fake_in_process(fake_module):
    saved = daw.pedalboard.load_plugin
    daw.pedalboard.load_plugin = fake_module.load_plugin
    try:
        yield
    finally:
        daw.pedalboard.load_plugin = saved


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
    spec = importlib.util.spec_from_file_location("fake_pedalboard_for_daw", stub_file)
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


with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    stub_file = stub_dir / "pedalboard.py"
    stub_file.write_text(STUB_SOURCE, encoding="utf-8")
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
    fake_plugin.write_bytes(b"not a real vst3; stub pedalboard ignores contents")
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

    # The disabled cache key is exactly the pre-feature formula.
    src = project.resolve_song_asset(host_song, song_track["source"])
    old_payload = {
        "source_sha256": project.file_sha256(src),
        "kind": song_track["kind"],
        "engine": song_track["engine"],
        "clips": song_track.get("clips"),
        "fx": song_track.get("fx") or [],
        "bpm": 120.0,
        "render_frames": timeline_frames,
    }
    old_key = hashlib.sha256(json.dumps(old_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert daw._track_cache_key(host_song, song_track, 120.0, timeline_frames, 0, timeline_frames) == old_key
    assert daw._track_cache_key(host_song, song_track, 120.0, timeline_frames, 0, timeline_frames, vst_host_mode="in-process") == old_key
    assert daw._track_cache_key(host_song, song_track, 120.0, timeline_frames, 0, timeline_frames, vst_host_mode="process") != old_key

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

print("PASS vst_host")
