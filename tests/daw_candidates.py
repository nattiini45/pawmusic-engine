"""Verification suite for measured master candidates in Tools/daw.py.

Covers default and custom strategy generation, the documented deterministic
ranking (order, components, tie-break, no-target fallback), the baseline's byte
identity with a normal render, applying a candidate's master, determinism and
the stored ranked set.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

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


def _meas(lufs: float = -14.0, lra: float = 6.0, tp: float = -1.0, spectral: float | None = None) -> dict:
    return {
        "integrated_lufs": lufs,
        "loudness_range_lu": lra,
        "true_peak_dbtp": tp,
        "max_momentary_lufs": lufs + 2.0,
        "max_short_term_lufs": lufs + 1.0,
        "peak_dbfs": tp,
        "rms_dbfs": lufs,
        "stereo_correlation": 0.8,
        "spectral_distance_db": spectral,
    }


def _entry(sid: str, index: int, master: dict, measurements: dict) -> dict:
    return {"id": sid, "index": index, "label": sid, "master": master, "measurements": measurements}


with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)

    # ------------------------------------------------------------------
    # 1. Ranking formula, order, tie-break and no-target fallback (pure)
    # ------------------------------------------------------------------
    baseline_master = {"normalize": False, "ceiling_db": -1.0}
    targeted = {"normalize": True, "loudness_target_lufs": -14.0, "true_peak_ceiling_dbtp": -1.0}
    entries = [
        # untargeted, 0.5 dB above its -1 dB ceiling -> 8 * 0.5 = 4.0
        _entry("baseline", 0, baseline_master, _meas(lufs=-18.0, lra=8.0, tp=-0.5)),
        # misses its -14 target by 1 LU -> 3 * 1.0 = 3.0
        _entry("miss", 1, targeted, _meas(lufs=-13.0, lra=8.0, tp=-1.0)),
        # hits the target, overshoots the ceiling by 0.5 dB -> 8 * 0.5 = 4.0
        _entry("hot", 2, targeted, _meas(lufs=-14.0, lra=8.0, tp=-0.5)),
        # hits the target, loses 1 LU of range -> 0.5, spectral distance 1.5 -> 2.0
        _entry("squashed", 3, targeted, _meas(lufs=-14.0, lra=7.0, tp=-1.2, spectral=1.5)),
        # hits the target cleanly -> 0.0
        _entry("clean", 4, targeted, _meas(lufs=-14.0, lra=8.0, tp=-1.4)),
        # identical to clean at a later index: must sort after clean
        _entry("clean-later", 5, targeted, _meas(lufs=-14.0, lra=8.0, tp=-1.4)),
    ]
    ranked, ranking = daw.rank_master_candidates(entries)
    assert [c["id"] for c in ranked] == ["clean", "clean-later", "squashed", "miss", "baseline", "hot"], [c["id"] for c in ranked]
    assert [c["rank"] for c in ranked] == [1, 2, 3, 4, 5, 6]
    by_id = {c["id"]: c for c in ranked}
    assert by_id["clean"]["score"]["total"] == 0.0
    assert by_id["squashed"]["score"]["total"] == 2.0
    assert by_id["miss"]["score"]["total"] == 3.0
    assert by_id["baseline"]["score"]["total"] == 4.0
    assert by_id["hot"]["score"]["total"] == 4.0
    assert by_id["baseline"]["score"]["components"]["target_error_lu"] is None
    assert by_id["hot"]["score"]["components"]["tp_overshoot_db"] == 0.5
    assert by_id["squashed"]["score"]["components"]["lra_loss_lu"] == 1.0
    assert by_id["squashed"]["score"]["components"]["spectral_distance_cost"] == 1.5
    assert by_id["squashed"]["score"]["mode"] == "targeted"
    assert by_id["baseline"]["score"]["mode"] == "no_target"
    assert ranking["mode"] == "targeted" and ranking["has_target"] is True and ranking["has_reference"] is True
    assert ranking["formula"] == "score = 3 * target_error_lu + 8 * tp_overshoot_db + 0.5 * lra_loss_lu + 1 * spectral_distance_db"
    assert ranking["weights"] == {"target_error": 3.0, "tp_overshoot": 8.0, "lra_loss": 0.5, "spectral_distance": 1.0}
    assert "loudness target" in ranking["message"] and "candidate index" in ranking["message"]
    # deterministic: the same entries give the same order, scores and ranking
    ranked_again, ranking_again = daw.rank_master_candidates([dict(e) for e in entries])
    assert [(c["id"], c["rank"], c["score"]["total"]) for c in ranked_again] == [(c["id"], c["rank"], c["score"]["total"]) for c in ranked]
    assert ranking_again == ranking

    # No candidate has an active target (normalize off, even with a target value set):
    # the fallback ranking is by true-peak safety and loudness range and says so.
    plain = [
        _entry("baseline", 0, {"normalize": False, "ceiling_db": -1.0}, _meas(lra=6.0, tp=-0.5)),
        _entry("safe", 1, {"normalize": False, "ceiling_db": -2.0}, _meas(lra=6.0, tp=-2.0)),
        _entry("squeezed", 2, {"normalize": False, "ceiling_db": -2.0}, _meas(lra=3.0, tp=-2.0)),
        _entry("target-off", 3, {"normalize": False, "loudness_target_lufs": -14.0, "ceiling_db": -2.0}, _meas(lra=6.0, tp=-2.0)),
        _entry("target-on-no-value", 4, {"normalize": True, "loudness_target_lufs": None, "ceiling_db": -2.0}, _meas(lra=6.0, tp=-2.0)),
    ]
    ranked_plain, ranking_plain = daw.rank_master_candidates(plain)
    assert ranking_plain["mode"] == "no_target" and ranking_plain["has_target"] is False
    assert ranking_plain["formula"] == "score = 8 * tp_overshoot_db + 0.5 * lra_loss_lu + 1 * spectral_distance_db"
    assert "target_error_lu" not in ranking_plain["formula"]
    assert "No loudness target is set" in ranking_plain["message"]
    assert [c["id"] for c in ranked_plain] == ["safe", "target-off", "target-on-no-value", "squeezed", "baseline"], [c["id"] for c in ranked_plain]

    # ------------------------------------------------------------------
    # 2. Candidate generation, measurements, baseline identity, applying
    # ------------------------------------------------------------------
    song_dir = tmp_path / "CandSong"
    project.init_song(song_dir, name="Cand Song", bpm=120.0, key="C", bars=2)
    t = np.arange(int(4.5 * S), dtype=np.float32) / S
    env = np.where(t < 2.0, 1.0, 0.25).astype(np.float32)
    left = 0.3 * env * np.sin(2.0 * math.pi * 220.0 * t) + 0.05 * env * np.sin(2.0 * math.pi * 660.0 * t)
    right = 0.25 * env * np.sin(2.0 * math.pi * 220.0 * t + 0.3) + 0.05 * env * np.sin(2.0 * math.pi * 880.0 * t)
    sf.write(str(song_dir / "stems/tone.wav"), np.stack([left, right], axis=1).astype(np.float32), S, subtype="FLOAT")
    project.add_track(song_dir, "tone", "stem", "stems/tone.wav")
    song_master = copy.deepcopy(project.load_song(song_dir)["master"])

    normal = daw.render_song(song_dir, tag="plain")
    candidates = daw.render_master_candidates(song_dir, "cand")
    assert isinstance(candidates, list) and len(candidates) == 5, len(candidates)  # baseline + 4 default variations, never more than five
    ids = [c["id"] for c in candidates]
    assert len(set(ids)) == len(ids) and "baseline" in ids, ids
    baseline = next(c for c in candidates if c["id"] == "baseline")
    assert baseline["index"] == 0 and baseline["master"] == song_master
    # returned best first: ascending total, ties by candidate index
    keys = [(c["score"]["total"], c["index"]) for c in candidates]
    assert keys == sorted(keys), keys
    assert [c["rank"] for c in candidates] == [1, 2, 3, 4, 5]
    for c in candidates:
        for key in ("id", "index", "rank", "label", "tag", "master", "master_wav", "measurements", "score"):
            assert key in c, (c.get("id"), key)
        assert isinstance(c["label"], str) and c["label"].strip()
        assert isinstance(c["master"], dict) and set(c["master"]) == set(song_master)
        for key in ("integrated_lufs", "loudness_range_lu", "true_peak_dbtp", "max_momentary_lufs", "max_short_term_lufs", "peak_dbfs", "rms_dbfs", "stereo_correlation"):
            value = c["measurements"][key]
            assert isinstance(value, (int, float)) and math.isfinite(value), (c["id"], key, value)
        assert c["measurements"]["spectral_distance_db"] is None
        assert -1.0 <= c["measurements"]["stereo_correlation"] <= 1.0
        assert Path(c["master_wav"]).is_file()
        score = c["score"]
        comps = score["components"]
        expected_total = round(
            comps["target_error_cost"] + comps["tp_overshoot_cost"] + comps["lra_loss_cost"] + comps["spectral_distance_cost"], 4
        )
        assert score["total"] == expected_total, (c["id"], score["total"], expected_total)
        assert score["weights"] == daw.CANDIDATE_WEIGHTS and score["lower_is_better"] is True
    # the four default variations all normalize to a target and differ from the baseline
    assert sum(1 for c in candidates if c["master"].get("normalize")) == 4
    assert len({json.dumps(c["master"], sort_keys=True) for c in candidates}) == 5
    for c in candidates:
        if c["master"].get("normalize"):
            target = c["master"]["loudness_target_lufs"]
            assert c["score"]["components"]["target_lufs"] == target
            assert abs(c["measurements"]["integrated_lufs"] - target) < 1.5, (c["id"], c["measurements"]["integrated_lufs"], target)
            assert c["score"]["components"]["target_error_lu"] == round(abs(c["measurements"]["integrated_lufs"] - target), 3)
            assert c["measurements"]["true_peak_dbtp"] <= c["master"]["true_peak_ceiling_dbtp"] + 0.2, (c["id"], c["measurements"])
    # normal renders are byte-reproducible and the baseline is byte-identical to one
    normal_again = daw.render_song(song_dir, tag="plain-again")
    assert Path(normal["master_wav"]).read_bytes() == Path(normal_again["master_wav"]).read_bytes(), "normal renders must be byte-reproducible"
    assert Path(baseline["master_wav"]).read_bytes() == Path(normal["master_wav"]).read_bytes(), "baseline candidate must be byte-identical to a normal render"
    # rendering candidates did not touch song.json
    assert project.load_song(song_dir)["master"] == song_master
    # the stored set equals the returned list and carries the documented ranking
    stored = daw.load_master_candidates(song_dir, "cand")
    assert stored["tag"] == "cand"
    assert stored["candidates"] == candidates
    assert stored["ranking"]["mode"] == "targeted" and stored["ranking"]["has_reference"] is False
    assert "target_error_lu" in stored["ranking"]["formula"]
    assert stored["ranking"]["weights"] == daw.CANDIDATE_WEIGHTS
    assert "loudness target" in stored["ranking"]["message"] and "candidate index" in stored["ranking"]["message"]
    assert json.loads((song_dir / "renders" / "cand" / "master_candidates.json").read_text(encoding="utf-8")) == stored
    _expect_raises(FileNotFoundError, daw.load_master_candidates, song_dir, "never-ranked")

    # determinism: a second run gives the same candidates, measurements and scores
    second = daw.render_master_candidates(song_dir, "cand2")
    assert [(c["id"], c["index"], c["rank"], c["measurements"], c["score"]["total"]) for c in second] == [
        (c["id"], c["index"], c["rank"], c["measurements"], c["score"]["total"]) for c in candidates
    ]
    assert Path(next(c for c in second if c["id"] == "baseline")["master_wav"]).read_bytes() == Path(baseline["master_wav"]).read_bytes()

    # applying a candidate's master reproduces that candidate's render byte-for-byte
    applied_candidate = next(c for c in candidates if c["id"] != "baseline")
    song = project.load_song(song_dir)
    song["master"] = copy.deepcopy(applied_candidate["master"])
    project.save_song(song_dir, song)
    assert project.load_song(song_dir)["master"] == applied_candidate["master"]
    applied = daw.render_song(song_dir, tag="applied", encode_flac=False)
    assert Path(applied["master_wav"]).read_bytes() == Path(applied_candidate["master_wav"]).read_bytes(), "applying a candidate master must reproduce its render"
    song = project.load_song(song_dir)
    song["master"] = copy.deepcopy(song_master)
    project.save_song(song_dir, song)

    # ------------------------------------------------------------------
    # 3. Custom strategies, baseline always included, cap of five, validation
    # ------------------------------------------------------------------
    custom = daw.render_master_candidates(
        song_dir,
        "custom",
        [
            {"id": "loud", "label": "Loud", "master": {"normalize": True, "loudness_target_lufs": -10.0, "true_peak_ceiling_dbtp": -1.0}},
            {"id": "quiet", "label": "Quiet", "master": {"normalize": True, "loudness_target_lufs": -22.0, "true_peak_ceiling_dbtp": -1.0}},
            {"id": "current", "master": {}},  # equals the current master: deduplicated, the baseline is kept at index 0
        ],
    )
    assert {c["id"] for c in custom} == {"baseline", "loud", "quiet"} and len(custom) == 3, [c["id"] for c in custom]
    by_id = {c["id"]: c for c in custom}
    assert by_id["baseline"]["index"] == 0 and by_id["loud"]["index"] == 1 and by_id["quiet"]["index"] == 2
    assert by_id["loud"]["master"]["loudness_target_lufs"] == -10.0
    assert by_id["loud"]["master"]["gain_db"] == song_master["gain_db"]
    assert by_id["loud"]["master"]["ceiling_db"] == song_master["ceiling_db"]
    assert abs(by_id["quiet"]["measurements"]["integrated_lufs"] - (-22.0)) < 1.0
    assert [(c["score"]["total"], c["index"]) for c in custom] == sorted((c["score"]["total"], c["index"]) for c in custom)
    # a strategy without a label and id gets generated ones
    generated = daw.render_master_candidates(song_dir, "generated", [{"master": {"ceiling_db": -2.0}}])
    assert {c["id"] for c in generated} == {"baseline", "candidate-1"}
    assert next(c for c in generated if c["id"] == "candidate-1")["label"] == "candidate-1"

    # more than five candidates (baseline + 5) and invalid strategies are rejected
    _expect_raises(
        ValueError,
        daw.render_master_candidates,
        song_dir,
        "bad",
        [{"id": f"s{i}", "master": {"normalize": True, "loudness_target_lufs": -14.0 - i, "true_peak_ceiling_dbtp": -1.0}} for i in range(5)],
    )
    for bad in (
        "not a list",
        [{"id": "x", "master": {"bogus": 1}}],
        [{"id": "x", "master": {"loudness_target_lufs": "loud"}}],
        [{"id": "bad id!", "master": {}}],
        [{"id": "baseline", "master": {"gain_db": -3.0}}],
        [{"id": "x", "master": {"normalize": "yes"}}],
        [{"id": "x", "nope": 1}],
        ["not an object"],
        [{"id": "x", "master": {"reference": {"match": ["rms"]}}}],
    ):
        _expect_raises(ValueError, daw.render_master_candidates, song_dir, "bad", bad)
    # failed validation leaves no stored set for that tag
    _expect_raises(FileNotFoundError, daw.load_master_candidates, song_dir, "bad")

    # ------------------------------------------------------------------
    # 4. No-target strategies report the fallback ranking mode in the response
    # ------------------------------------------------------------------
    plain_set = daw.render_master_candidates(song_dir, "plainset", [{"id": "limp", "label": "Ceiling -3 dB", "master": {"ceiling_db": -3.0}}])
    stored_plain = daw.load_master_candidates(song_dir, "plainset")
    assert stored_plain["ranking"]["mode"] == "no_target" and stored_plain["ranking"]["has_target"] is False
    assert "target_error_lu" not in stored_plain["ranking"]["formula"]
    assert "No loudness target is set" in stored_plain["ranking"]["message"]
    assert {c["id"] for c in plain_set} == {"baseline", "limp"}
    by_id = {c["id"]: c for c in plain_set}
    assert by_id["limp"]["score"]["components"]["target_error_lu"] is None
    assert by_id["limp"]["score"]["mode"] == "no_target"
    assert by_id["limp"]["score"]["components"]["tp_ceiling_dbtp"] == -3.0
    assert by_id["limp"]["score"]["components"]["tp_overshoot_db"] == round(
        max(0.0, by_id["limp"]["measurements"]["true_peak_dbtp"] - (-3.0)), 3
    )

    # ------------------------------------------------------------------
    # 5. With a master reference every candidate carries its spectral distance
    # ------------------------------------------------------------------
    ref_signal = np.stack(
        [0.3 * env * np.sin(2.0 * math.pi * 110.0 * t), 0.25 * env * np.sin(2.0 * math.pi * 110.0 * t + 0.2)], axis=1
    ).astype(np.float32)
    sf.write(str(song_dir / "stems/ref.wav"), ref_signal, S, subtype="FLOAT")
    rs = project.load_song(song_dir)
    rs["master"]["reference"] = {"path": "stems/ref.wav", "match": ["spectrum"], "amount": 0.5}
    project.save_song(song_dir, rs)
    ref_set = daw.render_master_candidates(
        song_dir,
        "refset",
        [
            {"id": "match-full", "master": {"reference": {"path": "stems/ref.wav", "match": ["spectrum"], "amount": 1.0}}},
            {"id": "match-none", "master": {"reference": {"path": "stems/ref.wav", "match": ["spectrum"], "amount": 0.0}}},
        ],
    )
    stored_ref = daw.load_master_candidates(song_dir, "refset")
    assert stored_ref["ranking"]["has_reference"] is True
    assert "spectral distance to the reference" in stored_ref["ranking"]["message"]
    by_id = {c["id"]: c for c in ref_set}
    assert set(by_id) == {"baseline", "match-full", "match-none"}
    for c in ref_set:
        distance = c["measurements"]["spectral_distance_db"]
        assert isinstance(distance, float) and math.isfinite(distance), (c["id"], distance)
        assert c["score"]["components"]["spectral_distance_db"] == distance
        assert c["score"]["components"]["spectral_distance_cost"] == round(1.0 * distance, 4)
        assert c["score"]["total"] == round(
            c["score"]["components"]["target_error_cost"]
            + c["score"]["components"]["tp_overshoot_cost"]
            + c["score"]["components"]["lra_loss_cost"]
            + c["score"]["components"]["spectral_distance_cost"],
            4,
        )
    assert by_id["match-full"]["measurements"]["spectral_distance_db"] < by_id["match-none"]["measurements"]["spectral_distance_db"], (
        by_id["match-full"]["measurements"],
        by_id["match-none"]["measurements"],
    )

    # ------------------------------------------------------------------
    # 6. A note past the song end: ranking warns, renders and exports still refuse
    # ------------------------------------------------------------------
    cut = tmp_path / "Cut"
    project.init_song(cut, bars=1)
    midi_ops.from_json({"bpm": 120, "notes": [{"beat": 3.0, "dur": 8.0, "pitch": 64, "vel": 90}]}, cut / "midi/a.mid")
    project.add_track(cut, "a", "midi", "midi/a.mid")
    ranked_cut = daw.render_master_candidates(cut, "rank")
    assert len(ranked_cut) > 1
    for c in daw.load_master_candidates(cut, "rank")["candidates"]:
        assert any("sounding past the song end" in w for w in c["warnings"]), c["warnings"]
    receipt = json.loads((cut / "renders/rank/render_receipt.json").read_text(encoding="utf-8"))
    assert receipt["truncation_accepted"] is False
    _expect_raises(ValueError, daw.render_song, cut, tag="full", encode_flac=False, measure_loudness=False, final=True)
    _expect_raises(ValueError, daw.export_dawproject, cut, tmp_path / "cut.dawproject", "rank")

print("PASS daw_candidates")
