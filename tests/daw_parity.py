"""Verification suite for DAW-parity engine additions.

Covers range renders with pre-roll, send/fx automation with segmented effect
state, the master chain, loudness normalisation, reference matching, sections,
journal-backed undo/redo and snapshot restore.
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pedalboard
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

import compare
import daw
import midi_ops
import project

S = 48000


def _expect_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} from {fn.__name__}, but call succeeded")


def _rms_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(max(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))), 1e-12)))


def _spec_error(a: np.ndarray, b: np.ndarray) -> float:
    centres, da = compare.thirds(a)
    _, db = compare.thirds(b)
    diff = da - db
    sel = (centres >= 60) & (centres <= 6000)
    diff = diff - np.median(diff[sel])
    return float(np.mean(np.abs(diff[sel])))


with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)

    # ------------------------------------------------------------------
    # 1. Automation curve semantics and pan clamp
    # ------------------------------------------------------------------
    bar_s = 2.0
    curve = daw._automation_curve([[0.5, -6.0], [1.5, 0.0]], 0.0, bar_s, int(2 * bar_s * S), 0)
    for bar, expected in ((0.0, -6.0), (0.5, -6.0), (1.0, -3.0), (1.5, 0.0), (2.0, 0.0)):
        idx = min(int(round(bar * bar_s * S)), len(curve) - 1)
        assert abs(float(curve[idx]) - expected) < 1e-4, (bar, float(curve[idx]), expected)
    offset = int(round(bar_s * S))
    curve_off = daw._automation_curve([[0.5, -6.0], [1.5, 0.0]], 0.0, bar_s, int(bar_s * S), offset)
    assert abs(float(curve_off[0]) - (-3.0)) < 1e-4
    ones = np.ones((16, 2), dtype=np.float32)
    paned = daw._apply_pan_and_gain(ones, 0.0, 0.0, {"pan": [[0.0, 5.0]]}, bar_s)
    assert abs(float(paned[0, 0])) < 1e-6
    assert abs(float(paned[0, 1]) - math.sqrt(2.0)) < 1e-5

    # ------------------------------------------------------------------
    # 2. Range render vs the same slice of a full render
    # ------------------------------------------------------------------
    song_dir = tmp_path / "ParitySong"
    project.init_song(song_dir, name="Parity Song", bpm=120.0, key="C", bars=4)
    midi_ops.from_json(
        {"bpm": 120, "notes": [{"beat": float(b * 2), "dur": 0.5, "pitch": 48 + (b % 5) * 3, "vel": 100} for b in range(16)]},
        song_dir / "midi/synth.mid",
    )
    midi_ops.from_json(
        {"bpm": 120, "notes": [{"beat": float(b), "dur": 0.25, "pitch": 36 if b % 2 == 0 else 42, "vel": 110, "ch": 9} for b in range(32)]},
        song_dir / "midi/drums.mid",
    )
    t = np.arange(int(9.0 * S), dtype=np.float32) / S
    tone = np.stack([0.15 * np.sin(2 * np.pi * 220 * t), 0.10 * np.sin(2 * np.pi * 330 * t)], axis=1).astype(np.float32)
    sf.write(str(song_dir / "stems/tone.wav"), tone, S, subtype="FLOAT")
    project.add_track(
        song_dir, "synth", "midi", "midi/synth.mid",
        engine={"type": "synth", "name": "pluck"}, gain_db=-3.0, pan=-0.2, sends={"room": -12.0},
        fx=[{"fx": "Reverb", "room_size": 0.6, "wet_level": 0.25, "dry_level": 0.75}],
    )
    project.add_track(song_dir, "tone", "stem", "stems/tone.wav", gain_db=-4.0, pan=0.2, sends={"room": -15.0})
    project.add_track(song_dir, "drums", "midi", "midi/drums.mid", engine={"type": "synth", "name": "kit"}, sends={"room": -18.0})
    sg = project.load_song(song_dir)
    sg["master"]["sidechain"] = {"key_track": "drums", "targets": {"tone": 0.35}, "attack_ms": 5, "release_ms": 120}
    project.save_song(song_dir, sg)

    full = daw.render_song(song_dir, tag="full", encode_flac=False, measure_loudness=True)
    rng = daw.render_song(song_dir, tag="range", encode_flac=False, measure_loudness=False, start_bar=2, end_bar=3, preroll_s=2.0)
    assert full["range"]["trimmed"] is False and rng["range"]["trimmed"] is True
    assert rng["range"]["start_bar"] == 2.0 and rng["range"]["end_bar"] == 3.0 and rng["range"]["preroll_s"] == 2.0
    assert rng["range"]["preroll_frames"] == int(round(2.0 * S))
    bar_frames = int(round(2.0 * S))
    assert rng["frames"] == bar_frames and rng["range"]["frames"] == bar_frames
    x_full, _ = sf.read(full["master_wav"], dtype="float32")
    x_rng, _ = sf.read(rng["master_wav"], dtype="float32")
    assert len(x_rng) == bar_frames and len(x_full) == int(round((4 * 2.0 + 2.0) * S))
    expected = x_full[2 * bar_frames : 3 * bar_frames]
    assert len(expected) == len(x_rng)
    residual = float(np.max(np.abs(x_rng - expected)))
    rel_db = 20.0 * math.log10(max(residual / max(float(np.max(np.abs(expected))), 1e-12), 1e-12))
    assert rel_db < -60.0, ("range render residual too high", residual, rel_db)
    for rel in ("stems/synth.wav", "stems/tone.wav", "stems/drums.wav", "returns/room.wav"):
        info = sf.info(str(song_dir / "renders/range" / rel))
        assert info.frames == bar_frames, (rel, info.frames)
    loud = full["loudness"]
    for key in ("lufs", "lra", "true_peak_dbtp", "true_peak_dbfs", "max_momentary", "max_short_term"):
        assert key in loud and isinstance(loud[key], (int, float)) and math.isfinite(loud[key]), (key, loud)
    assert loud["max_momentary"] >= loud["lufs"] - 1e-6
    for bad in (
        dict(start_bar=3, end_bar=2),
        dict(start_bar=4),
        dict(end_bar=5),
        dict(start_bar=0, end_bar=0),
        dict(preroll_s=-1.0),
    ):
        _expect_raises(ValueError, daw.render_song, song_dir, tag="bad_range", encode_flac=False, measure_loudness=False, **bad)

    # ------------------------------------------------------------------
    # 3. Send automation, fx automation and segmented FX continuity
    # ------------------------------------------------------------------
    auto_song = tmp_path / "AutoSong"
    project.init_song(auto_song, name="Auto Song", bpm=120.0, key="C", bars=2)
    t = np.arange(int(6.0 * S), dtype=np.float32) / S
    auto_tone = np.stack([0.2 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1).astype(np.float32)
    sf.write(str(auto_song / "stems/tone.wav"), auto_tone, S, subtype="FLOAT")
    project.add_track(auto_song, "tone", "stem", "stems/tone.wav", sends={"room": -60.0})
    project.update_track(auto_song, "tone", automation={"sends": {"room": [[0.0, -60.0], [2.0, 0.0]]}})
    r_send_auto = daw.render_song(auto_song, tag="send_auto", encode_flac=False, measure_loudness=False)
    x_send, _ = sf.read(auto_song / "renders/send_auto/returns/room.wav", dtype="float32")
    assert _rms_db(x_send[bar_frames : 2 * bar_frames]) > _rms_db(x_send[:bar_frames]) + 20.0
    project.update_track(auto_song, "tone", automation={})
    r_send_static = daw.render_song(auto_song, tag="send_static", encode_flac=False, measure_loudness=False)
    x_static, _ = sf.read(auto_song / "renders/send_static/returns/room.wav", dtype="float32")
    assert not np.array_equal(x_static, x_send)

    project.update_track(
        auto_song, "tone", sends={},
        fx=[{"fx": "Gain", "gain_db": 0.0}],
        automation={"fx": [{"stage": 0, "param": "gain_db", "points": [[0.0, 0.0], [2.0, -12.0]]}]},
    )
    r_fx_auto = daw.render_song(auto_song, tag="fx_auto", encode_flac=False, measure_loudness=False)
    x_fx, _ = sf.read(auto_song / "renders/fx_auto/stems/tone.wav", dtype="float32")
    assert _rms_db(x_fx[bar_frames : 2 * bar_frames]) < _rms_db(x_fx[:bar_frames]) - 4.0
    project.update_track(auto_song, "tone", automation={})
    r_fx_static = daw.render_song(auto_song, tag="fx_static", encode_flac=False, measure_loudness=False)
    x_fx_static, _ = sf.read(auto_song / "renders/fx_static/stems/tone.wav", dtype="float32")
    assert not np.array_equal(x_fx_static, x_fx)

    rng = np.random.default_rng(7)
    probe = (rng.standard_normal((2, 2 * S)).astype(np.float32) * 0.1).T.copy()
    for name, factory, param, value in (
        ("Reverb", lambda: pedalboard.Reverb(room_size=0.85, wet_level=0.5, dry_level=0.5), "wet_level", 0.5),
        ("Delay", lambda: pedalboard.Delay(delay_seconds=0.3, feedback=0.55, mix=0.5), "mix", 0.5),
    ):
        plain = daw._apply_fx_stages(probe, [factory()])
        const_auto = daw._apply_fx_stages_automated(
            probe, [factory()], [{"stage": 0, "param": param, "points": [[0.0, value], [4.0, value]]}], bar_s, 0
        )
        boundary = float(np.max(np.abs(const_auto - plain)))
        assert boundary < 1e-6, (name, "block boundary changed the effect", boundary)
        varied = daw._apply_fx_stages_automated(
            probe, [factory()], [{"stage": 0, "param": param, "points": [[0.0, value * 0.1], [4.0, value * 1.5]]}], bar_s, 0
        )
        assert float(np.max(np.abs(varied - const_auto))) > 1e-3, (name, "automation had no effect")
    _expect_raises(ValueError, daw._apply_fx_stages_automated, probe, [pedalboard.Reverb()], [{"stage": 3, "param": "wet_level", "points": [[0, 0.5]]}], bar_s)
    _expect_raises(ValueError, daw._apply_fx_stages_automated, probe, [pedalboard.Reverb()], [{"stage": 0, "param": "nope", "points": [[0, 0.5]]}], bar_s)

    # ------------------------------------------------------------------
    # 4. Master chain identity when empty, and gain when set
    # ------------------------------------------------------------------
    assert daw.master_chain_stages({}) == []
    assert daw.master_chain_stages({"master": {}}) == []
    assert daw.master_chain_stages({"master": {"fx": []}}) == []
    assert len(daw.master_chain_stages({"master": {"fx": [{"fx": "Gain", "gain_db": -6.0}]}})) == 1

    master_song = tmp_path / "MasterSong"
    project.init_song(master_song, name="Master Song", bpm=120.0, key="C", bars=2)
    t = np.arange(int(6.0 * S), dtype=np.float32) / S
    master_tone = np.stack([0.2 * np.sin(2 * np.pi * 220 * t), 0.15 * np.sin(2 * np.pi * 330 * t)], axis=1).astype(np.float32)
    sf.write(str(master_song / "stems/tone.wav"), master_tone, S, subtype="FLOAT")
    project.add_track(master_song, "tone", "stem", "stems/tone.wav")
    ms = project.load_song(master_song)
    ms["master"]["ceiling_db"] = None
    ms["master"].pop("fx", None)
    project.save_song(master_song, ms)
    r_absent = daw.render_song(master_song, tag="m_absent", encode_flac=False, measure_loudness=False)
    ms = project.load_song(master_song)
    ms["master"]["fx"] = []
    project.save_song(master_song, ms)
    r_empty = daw.render_song(master_song, tag="m_empty", encode_flac=False, measure_loudness=False)
    a_absent, _ = sf.read(r_absent["master_wav"], dtype="float32")
    a_empty, _ = sf.read(r_empty["master_wav"], dtype="float32")
    assert np.array_equal(a_absent, a_empty), "empty master.fx must be a no-op"
    assert r_absent["master"]["fx"] == [] and r_empty["master"]["fx"] == []
    assert r_absent["master"]["normalized"] is False and r_absent["master"]["target"] is None
    ms = project.load_song(master_song)
    ms["master"]["fx"] = [{"fx": "Gain", "gain_db": -6.0}]
    project.save_song(master_song, ms)
    r_gain = daw.render_song(master_song, tag="m_gain", encode_flac=False, measure_loudness=False)
    a_gain, _ = sf.read(r_gain["master_wav"], dtype="float32")
    assert np.allclose(a_gain, a_absent * np.float32(10.0 ** (-6.0 / 20.0)), atol=1e-6, rtol=1e-5)
    assert r_gain["master"]["fx"] == [{"fx": "Gain", "gain_db": -6.0}]
    # The master chain runs before the limiter: a +24 dB chain is bounded by the limiter,
    # whereas limiter-then-gain would leave a peak about 16x the limiter output.
    ms = project.load_song(master_song)
    ms["master"]["fx"] = [{"fx": "Gain", "gain_db": 24.0}]
    ms["master"]["ceiling_db"] = -1.0
    project.save_song(master_song, ms)
    r_chain_lim = daw.render_song(master_song, tag="m_chain_lim", encode_flac=False, measure_loudness=False)
    a_cl, _ = sf.read(r_chain_lim["master_wav"], dtype="float32")
    assert float(np.max(np.abs(a_cl))) < 2.0, float(np.max(np.abs(a_cl)))
    assert float(np.max(np.abs(a_cl))) > 0.5, float(np.max(np.abs(a_cl)))

    # ------------------------------------------------------------------
    # 5. Loudness normalisation to target with a true-peak ceiling
    # ------------------------------------------------------------------
    norm_song = tmp_path / "NormSong"
    project.init_song(norm_song, name="Norm Song", bpm=120.0, key="C", bars=2)
    sf.write(str(norm_song / "stems/tone.wav"), master_tone, S, subtype="FLOAT")
    project.add_track(norm_song, "tone", "stem", "stems/tone.wav")
    ns = project.load_song(norm_song)
    ns["master"]["ceiling_db"] = None
    ns["master"]["normalize"] = True
    ns["master"]["loudness_target_lufs"] = -18.0
    ns["master"]["true_peak_ceiling_dbtp"] = -1.0
    project.save_song(norm_song, ns)
    r_norm = daw.render_song(norm_song, tag="norm", encode_flac=False, measure_loudness=True)
    assert abs(r_norm["loudness"]["lufs"] - (-18.0)) < 0.5, r_norm["loudness"]
    assert r_norm["loudness"]["true_peak_dbtp"] <= -1.0 + 0.2
    assert r_norm["master"]["normalized"] is True
    assert r_norm["master"]["target"] == -18.0
    assert r_norm["master"]["normalize_gain_db"] is not None
    ns = project.load_song(norm_song)
    ns["master"]["loudness_target_lufs"] = -6.0
    ns["master"]["true_peak_ceiling_dbtp"] = -12.0
    project.save_song(norm_song, ns)
    r_ceiling = daw.render_song(norm_song, tag="norm_ceiling", encode_flac=False, measure_loudness=True)
    assert r_ceiling["loudness"]["true_peak_dbtp"] <= -12.0 + 0.2, r_ceiling["loudness"]
    assert r_ceiling["master"]["normalized"] is True
    ns = project.load_song(norm_song)
    ns["master"]["normalize"] = False
    ns["master"]["loudness_target_lufs"] = -30.0
    project.save_song(norm_song, ns)
    r_off = daw.render_song(norm_song, tag="norm_off", encode_flac=False, measure_loudness=True)
    assert r_off["master"]["normalized"] is False
    assert abs(r_off["loudness"]["lufs"] - (-30.0)) > 2.0

    # ------------------------------------------------------------------
    # 6. Reference matching moves spectrum, width, RMS and peak to reference
    # ------------------------------------------------------------------
    ref_song = tmp_path / "RefSong"
    project.init_song(ref_song, name="Ref Song", bpm=120.0, key="C", bars=2)
    noise = np.random.default_rng(11).standard_normal((len(master_tone), 2))
    noisy_tone = (master_tone + 0.04 * noise).astype(np.float32)
    sf.write(str(ref_song / "stems/tone.wav"), noisy_tone, S, subtype="FLOAT")
    project.add_track(ref_song, "tone", "stem", "stems/tone.wav")
    rs = project.load_song(ref_song)
    rs["master"]["ceiling_db"] = None
    project.save_song(ref_song, rs)
    r_base = daw.render_song(ref_song, tag="ref_base", encode_flac=False, measure_loudness=False)
    mix, _ = sf.read(r_base["master_wav"], dtype="float32")
    sos = signal.butter(2, 700.0, btype="low", fs=S, output="sos")
    filtered = signal.sosfilt(sos, mix.astype(np.float64), axis=0)
    ref_audio = np.stack([filtered[:, 0] * 1.3 + 0.25 * filtered[:, 1], filtered[:, 1] * 1.3 + 0.25 * filtered[:, 0]], axis=1) * 1.4
    ref_audio = ref_audio.astype(np.float32)
    ref_rel = "stems/reference.wav"
    sf.write(str(ref_song / ref_rel), ref_audio, S, subtype="FLOAT")
    err_before = _spec_error(mix, ref_audio)
    matched = daw.apply_reference_match(mix, ref_audio, ["rms", "spectrum", "width", "peak"], 1.0)
    err_after = _spec_error(matched, ref_audio)
    assert err_after < err_before * 0.4, (err_before, err_after)
    rms_match = daw.apply_reference_match(mix, ref_audio, ["rms", "spectrum", "width"], 1.0)
    assert abs(_rms_db(rms_match) - _rms_db(ref_audio)) < 0.3, (_rms_db(rms_match), _rms_db(ref_audio))
    peak_match = daw.apply_reference_match(mix, ref_audio, ["peak"], 1.0)
    peak_db = lambda x: 20.0 * math.log10(max(float(np.max(np.abs(x))), 1e-12))
    assert abs(peak_db(peak_match) - peak_db(ref_audio)) < 0.1, (peak_db(peak_match), peak_db(ref_audio))
    assert _rms_db(matched) <= _rms_db(ref_audio) + 0.05
    side_before = compare.stereo(mix)["side_minus_mid_db"]
    side_after = compare.stereo(matched)["side_minus_mid_db"]
    side_ref = compare.stereo(ref_audio)["side_minus_mid_db"]
    assert abs(side_after - side_ref) <= abs(side_before - side_ref) + 0.2
    assert float(np.max(np.abs(matched))) <= float(np.max(np.abs(ref_audio))) * (1.0 + 1e-4)
    half = daw.apply_reference_match(mix, ref_audio, ["rms", "spectrum", "width", "peak"], 0.5)
    err_half = _spec_error(half, ref_audio)
    assert err_after < err_half < err_before, (err_after, err_half, err_before)
    none = daw.apply_reference_match(mix, ref_audio, ["rms", "spectrum", "width", "peak"], 0.0)
    assert np.array_equal(none, mix)
    from_path = daw.apply_reference_match(mix, ref_song / ref_rel, ["spectrum"], 1.0)
    assert _spec_error(from_path, ref_audio) < err_before * 0.6
    _expect_raises(ValueError, daw.apply_reference_match, mix, ref_audio, ["bogus"], 1.0)
    _expect_raises(ValueError, daw.apply_reference_match, mix, ref_audio, ["rms"], 1.5)
    rs = project.load_song(ref_song)
    rs["master"]["reference"] = {"path": ref_rel, "match": ["rms", "spectrum", "width", "peak"], "amount": 1.0}
    project.save_song(ref_song, rs)
    r_ref = daw.render_song(ref_song, tag="ref_match", encode_flac=False, measure_loudness=False)
    assert r_ref["reference"] is not None
    assert r_ref["reference"]["path"] == ref_rel and r_ref["reference"]["amount"] == 1.0
    rendered_mix, _ = sf.read(r_ref["master_wav"], dtype="float32")
    err_render_after = _spec_error(rendered_mix, ref_audio)
    assert err_render_after < err_before * 0.4, (err_before, err_render_after)

    # ------------------------------------------------------------------
    # 7. Sections validation and storage
    # ------------------------------------------------------------------
    sections = project.set_sections(
        song_dir,
        [
            {"id": "chorus", "name": "Chorus", "start_bar": 2, "end_bar": 4},
            {"id": "intro", "name": "Intro", "start_bar": 0, "end_bar": 2, "color": "#6b8cff"},
        ],
    )
    assert [s["id"] for s in sections] == ["intro", "chorus"]
    assert sections[1]["color"] == "#6b8cff"
    assert project.load_song(song_dir)["sections"] == sections
    for bad in (
        [{"id": "a", "start_bar": 0, "end_bar": 2}, {"id": "b", "start_bar": 1, "end_bar": 3}],
        [{"id": "a", "start_bar": 0, "end_bar": 1}, {"id": "a", "start_bar": 1, "end_bar": 2}],
        [{"id": "a", "start_bar": 2, "end_bar": 2}],
        [{"id": "a", "start_bar": 3, "end_bar": 2}],
        [{"id": "a", "start_bar": -1, "end_bar": 2}],
        [{"start_bar": 0, "end_bar": 1}],
        [{"id": "a", "start_bar": "0", "end_bar": 1}],
        {"id": "a", "start_bar": 0, "end_bar": 1},
        ["not a dict"],
    ):
        _expect_raises(ValueError, project.set_sections, song_dir, bad)
    assert project.load_song(song_dir)["sections"] == sections

    # ------------------------------------------------------------------
    # 8. Undo/redo restores song.json byte-for-byte across every mutation kind
    # ------------------------------------------------------------------
    undo_song = tmp_path / "UndoSong"
    project.init_song(undo_song, name="Undo Song", bpm=120.0, key="C", bars=2)
    states: list[bytes] = []

    def _snap() -> None:
        states.append((undo_song / "song.json").read_bytes())

    _snap()
    midi_ops.from_json(
        {"bpm": 120, "notes": [{"beat": 0.0, "dur": 0.5, "pitch": 60, "vel": 100}, {"beat": 1.0, "dur": 0.5, "pitch": 64, "vel": 100}]},
        undo_song / "midi/lead.mid",
    )
    project.record_state(undo_song, "midi source")
    _snap()
    project.add_track(undo_song, "lead", "midi", "midi/lead.mid", engine={"type": "synth", "name": "pluck"})
    _snap()
    project.update_track(undo_song, "lead", gain_db=-3.0, pan=0.25)
    _snap()
    project.update_track(undo_song, "lead", fx=[{"fx": "Reverb", "room_size": 0.4, "wet_level": 0.2, "dry_level": 0.8}], sends={"room": -9.0})
    _snap()
    project.update_track(
        undo_song, "lead",
        automation={
            "gain_db": [[0.0, -3.0], [2.0, 0.0]],
            "pan": [[0.0, -0.5], [1.0, 0.5]],
            "sends": {"room": [[0.0, -12.0], [2.0, -3.0]]},
            "fx": [{"stage": 0, "param": "wet_level", "points": [[0.0, 0.1], [2.0, 0.6]]}],
        },
    )
    _snap()
    project.update_track(undo_song, "lead", engine={"type": "synth", "name": "pad", "params": {"attack_s": 0.05}})
    _snap()
    project.set_sections(undo_song, [{"id": "a", "name": "A", "start_bar": 0, "end_bar": 2}])
    _snap()
    us = project.load_song(undo_song)
    us["master"]["gain_db"] = -2.0
    us["master"]["normalize"] = True
    us["master"]["loudness_target_lufs"] = -14.0
    us["master"]["fx"] = [{"fx": "Limiter", "threshold_db": -1.0}]
    project.save_song(undo_song, us)
    _snap()
    us = project.load_song(undo_song)
    us["returns"]["room"]["gain_db"] = -4.0
    project.save_song(undo_song, us)
    _snap()
    assert len(states) == 10
    for i in range(len(states) - 1, 0, -1):
        res = project.undo(undo_song)
        assert res["action"] == "undo" and res["restored"] is True
        assert (undo_song / "song.json").read_bytes() == states[i - 1], f"undo step {i} did not restore song.json byte-for-byte"
        assert res["index"] == i - 1 and res["total"] == len(states)
    assert res["can_undo"] is False and res["can_redo"] is True
    _expect_raises(RuntimeError, project.undo, undo_song)
    for i in range(1, len(states)):
        res = project.redo(undo_song)
        assert res["action"] == "redo" and res["restored"] is True
        assert (undo_song / "song.json").read_bytes() == states[i], f"redo step {i} did not restore song.json byte-for-byte"
    assert res["can_redo"] is False and res["can_undo"] is True
    _expect_raises(RuntimeError, project.redo, undo_song)
    project.undo(undo_song)
    project.update_track(undo_song, "lead", gain_db=-1.0)
    _expect_raises(RuntimeError, project.redo, undo_song)

    # MIDI written outside save_song (as the bridge does) is undone and redone byte-for-byte.
    before_song = (undo_song / "song.json").read_bytes()
    before_midi = (undo_song / "midi/lead.mid").read_bytes()
    midi_ops.from_json({"bpm": 120, "notes": [{"beat": 0.0, "dur": 0.5, "pitch": 67, "vel": 90}]}, undo_song / "midi/lead.mid")
    after_midi = (undo_song / "midi/lead.mid").read_bytes()
    assert after_midi != before_midi
    project.undo(undo_song)
    assert (undo_song / "song.json").read_bytes() == before_song
    assert (undo_song / "midi/lead.mid").read_bytes() == before_midi
    project.redo(undo_song)
    assert (undo_song / "midi/lead.mid").read_bytes() == after_midi
    assert (undo_song / "song.json").read_bytes() == before_song

    m0 = (undo_song / "midi/lead.mid").read_bytes()
    midi_ops.from_json({"bpm": 120, "notes": [{"beat": 0.0, "dur": 0.5, "pitch": 69, "vel": 90}]}, undo_song / "midi/lead.mid")
    m1 = (undo_song / "midi/lead.mid").read_bytes()
    project.record_state(undo_song, "midi write 1")
    midi_ops.from_json({"bpm": 120, "notes": [{"beat": 0.0, "dur": 0.5, "pitch": 71, "vel": 90}]}, undo_song / "midi/lead.mid")
    m2 = (undo_song / "midi/lead.mid").read_bytes()
    project.record_state(undo_song, "midi write 2")
    project.undo(undo_song)
    assert (undo_song / "midi/lead.mid").read_bytes() == m1
    project.undo(undo_song)
    assert (undo_song / "midi/lead.mid").read_bytes() == m0
    project.redo(undo_song)
    assert (undo_song / "midi/lead.mid").read_bytes() == m1
    project.redo(undo_song)
    assert (undo_song / "midi/lead.mid").read_bytes() == m2

    # ------------------------------------------------------------------
    # 9. Snapshot restore wraps checkout
    # ------------------------------------------------------------------
    snap_song = tmp_path / "SnapSong"
    project.init_song(snap_song, name="Snap Song", bpm=120.0, key="C", bars=2)
    sf.write(str(snap_song / "stems/tone.wav"), master_tone, S, subtype="FLOAT")
    project.add_track(snap_song, "tone", "stem", "stems/tone.wav")
    c1 = project.snapshot(snap_song, "v1")
    project.update_track(snap_song, "tone", gain_db=-6.0)
    c2 = project.snapshot(snap_song, "v2")
    v2_bytes = (snap_song / "song.json").read_bytes()
    project.update_track(snap_song, "tone", gain_db=-12.0)
    project.snapshot(snap_song, "v3")
    restored = project.restore_snapshot(snap_song, c2)
    assert restored["ref"] == c2 and restored["commit"] == c2
    assert isinstance(restored["branch"], str) and restored["branch"]
    assert (snap_song / "song.json").read_bytes() == v2_bytes
    assert project.load_song(snap_song)["tracks"]["tone"]["gain_db"] == -6.0
    _expect_raises(RuntimeError, project.restore_snapshot, snap_song, "no-such-ref")


    # ------------------------------------------------------------------
    # 10. Bypassed effect stages are skipped without shifting stage indices
    # ------------------------------------------------------------------
    bypass_song = tmp_path / "BypassSong"
    project.init_song(bypass_song, name="Bypass Song", bpm=120.0, key="C", bars=2)
    t = np.arange(int(6.0 * S), dtype=np.float32) / S
    bypass_tone = np.stack(
        [0.2 * np.sin(2 * np.pi * 220 * t), 0.15 * np.sin(2 * np.pi * 330 * t)], axis=1
    ).astype(np.float32)
    sf.write(str(bypass_song / "stems/tone.wav"), bypass_tone, S, subtype="FLOAT")
    project.add_track(bypass_song, "tone", "stem", "stems/tone.wav")
    bs = project.load_song(bypass_song)
    bs["master"]["ceiling_db"] = None
    bs["master"]["fx"] = []
    project.save_song(bypass_song, bs)

    probe = (np.random.default_rng(13).standard_normal((2, S)).astype(np.float32) * 0.1).T.copy()
    with_bypass = daw._resolve_fx_stages(
        [
            {"fx": "Gain", "gain_db": -6.0},
            {"fx": "Reverb", "room_size": 0.7, "wet_level": 0.5, "bypass": True},
            {"fx": "Gain", "gain_db": 3.0},
        ]
    )
    without = daw._resolve_fx_stages(
        [
            {"fx": "Gain", "gain_db": -6.0},
            {"fx": "Gain", "gain_db": 3.0},
        ]
    )
    assert len(with_bypass) == 3, "bypassed stage must stay in the chain"
    assert np.array_equal(daw._apply_fx_stages(probe, with_bypass), daw._apply_fx_stages(probe, without)), (
        "bypassed stage changed the audio"
    )
    _expect_raises(ValueError, daw._resolve_fx_stages, [{"fx": "Gain", "gain_db": 0.0, "bypass": "yes"}])

    # Track render with a bypassed Reverb equals the chain with the stage absent.
    project.update_track(
        bypass_song,
        "tone",
        fx=[
            {"fx": "HighpassFilter", "cutoff_frequency_hz": 200.0},
            {"fx": "Reverb", "room_size": 0.8, "wet_level": 0.6, "dry_level": 0.4, "bypass": True},
            {"fx": "Gain", "gain_db": -2.0},
        ],
    )
    r_bypass = daw.render_song(bypass_song, tag="bypass", encode_flac=False, measure_loudness=False)
    project.update_track(
        bypass_song,
        "tone",
        fx=[
            {"fx": "HighpassFilter", "cutoff_frequency_hz": 200.0},
            {"fx": "Gain", "gain_db": -2.0},
        ],
    )
    r_plain = daw.render_song(bypass_song, tag="plain", encode_flac=False, measure_loudness=False)
    x_bypass, _ = sf.read(r_bypass["master_wav"], dtype="float32")
    x_plain, _ = sf.read(r_plain["master_wav"], dtype="float32")
    assert np.array_equal(x_bypass, x_plain), "track bypass did not match the stage being absent"

    # A bypassed stage keeps its slot so automation indices on later stages stay stable.
    project.update_track(
        bypass_song,
        "tone",
        fx=[
            {"fx": "Reverb", "room_size": 0.8, "wet_level": 0.6, "bypass": True},
            {"fx": "Gain", "gain_db": 0.0},
        ],
        automation={
            "fx": [
                {"stage": 0, "param": "wet_level", "points": [[0.0, 0.1], [2.0, 0.9]]},
                {"stage": 1, "param": "gain_db", "points": [[0.0, 0.0], [2.0, -12.0]]},
            ]
        },
    )
    r_shift = daw.render_song(bypass_song, tag="shift", encode_flac=False, measure_loudness=False)
    project.update_track(
        bypass_song,
        "tone",
        fx=[{"fx": "Gain", "gain_db": 0.0}],
        automation={"fx": [{"stage": 0, "param": "gain_db", "points": [[0.0, 0.0], [2.0, -12.0]]}]},
    )
    r_noshift = daw.render_song(bypass_song, tag="noshift", encode_flac=False, measure_loudness=False)
    x_shift, _ = sf.read(bypass_song / "renders/shift/stems/tone.wav", dtype="float32")
    x_noshift, _ = sf.read(bypass_song / "renders/noshift/stems/tone.wav", dtype="float32")
    assert np.array_equal(x_shift, x_noshift), "bypassed stage shifted the automation stage index"
    assert _rms_db(x_shift[bar_frames : 2 * bar_frames]) < _rms_db(x_shift[:bar_frames]) - 4.0

    # A bypassed master stage is skipped end-to-end and the flag is kept in the receipt.
    project.update_track(bypass_song, "tone", fx=[], automation={})
    bs = project.load_song(bypass_song)
    bs["master"]["fx"] = [{"fx": "Gain", "gain_db": 9.0, "bypass": True}]
    project.save_song(bypass_song, bs)
    r_m_bypass = daw.render_song(bypass_song, tag="m_bypass", encode_flac=False, measure_loudness=False)
    bs = project.load_song(bypass_song)
    bs["master"]["fx"] = []
    project.save_song(bypass_song, bs)
    r_m_absent = daw.render_song(bypass_song, tag="m_absent", encode_flac=False, measure_loudness=False)
    m_bypass, _ = sf.read(r_m_bypass["master_wav"], dtype="float32")
    m_absent, _ = sf.read(r_m_absent["master_wav"], dtype="float32")
    assert np.array_equal(m_bypass, m_absent), "master bypass did not match the stage being absent"
    assert r_m_bypass["master"]["fx"] == [{"fx": "Gain", "gain_db": 9.0, "bypass": True}]

print("PASS daw_parity")
