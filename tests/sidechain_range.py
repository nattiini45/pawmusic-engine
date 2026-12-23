"""Range renders must duck sidechain targets exactly as the full song does.

The follower is normalised by its loudest point over the song. A range render
that only sees its own window normalises by a quieter peak and ducks deeper,
so a preview no longer matches the print of the same bars.
"""
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import daw
import midi_ops
import project

S = daw.S
BAR = 2 * S
# A range render without a sidechain already matches the full song to about
# -116 dBFS here; the sidechain must not cost more than that precision.
PARITY_DBFS = -100.0
SIDECHAIN = {"key_track": "drums", "targets": {"tone": 0.35}, "attack_ms": 5, "release_ms": 120}


def dbfs(x):
    return 20.0 * math.log10(max(float(np.max(np.abs(x))), 1e-30))


def kicks(loud):
    return [{"beat": float(b), "dur": 0.25, "pitch": 36, "vel": 127 if b in loud else 40, "ch": 9} for b in range(16)]


class SidechainRangeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        policy = patch.dict(os.environ, {"PAWMUSIC_TRUSTED_PLUGIN_DIRS": json.dumps([tmp.name])})
        policy.start()
        self.addCleanup(policy.stop)
        for name in ("current_branch", "current_commit"):
            mock = patch.object(project, name, return_value="test")
            mock.start()
            self.addCleanup(mock.stop)

    def song(self, loud, sidechain=SIDECHAIN, name="Song"):
        d = self.root / name
        project.init_song(d, name="Sidechain Range", bpm=120.0, bars=4)
        midi_ops.from_json(
            {"bpm": 120, "notes": [{"beat": float(b * 2), "dur": 0.5, "pitch": 48 + (b % 5) * 3, "vel": 100} for b in range(8)]},
            d / "midi/synth.mid",
        )
        midi_ops.from_json({"bpm": 120, "notes": kicks(loud)}, d / "midi/drums.mid")
        t = np.arange(9 * S, dtype=np.float32) / S
        tone = np.stack([0.15 * np.sin(2 * np.pi * 220 * t), 0.10 * np.sin(2 * np.pi * 330 * t)], axis=1)
        sf.write(str(d / "stems/tone.wav"), tone.astype(np.float32), S, subtype="FLOAT")
        project.add_track(
            d, "synth", "midi", "midi/synth.mid", engine={"type": "synth", "name": "pluck"}, gain_db=-3.0, pan=-0.2,
            sends={"room": -12.0}, fx=[{"fx": "Reverb", "room_size": 0.6, "wet_level": 0.25, "dry_level": 0.75}],
        )
        project.add_track(d, "tone", "stem", "stems/tone.wav", gain_db=-4.0, pan=0.2, sends={"room": -15.0})
        project.add_track(d, "drums", "midi", "midi/drums.mid", engine={"type": "synth", "name": "kit"}, sends={"room": -18.0})
        song = project.load_song(d)
        song["master"]["ceiling_db"] = None
        song["master"]["sidechain"] = sidechain
        project.save_song(d, song)
        return d

    def render(self, d, tag, **window):
        receipt = daw.render_song(d, tag=tag, encode_flac=False, measure_loudness=False, **window)
        out = {"master": sf.read(receipt["master_wav"], dtype="float64")[0]}
        for name in ("synth", "tone", "drums"):
            path = d / "renders" / tag / "stems" / f"{name}.wav"
            if path.is_file():
                out[name] = sf.read(str(path), dtype="float64")[0]
        out["room"] = sf.read(str(d / "renders" / tag / "returns/room.wav"), dtype="float64")[0]
        return out

    def assert_range_matches(self, d, start_bar, end_bar, preroll_s=2.0, exact=("tone", "drums")):
        full = self.render(d, "full")
        part = self.render(d, "range", start_bar=start_bar, end_bar=end_bar, preroll_s=preroll_s)
        lo, hi = start_bar * BAR, end_bar * BAR
        self.assertLess(dbfs(part["master"] - full["master"][lo:hi]), PARITY_DBFS)
        for name in exact:
            np.testing.assert_array_equal(part[name], full[name][lo:hi], err_msg=name)
        return full, part

    def test_loud_key_before_the_window(self):
        d = self.song(loud={0, 1, 2, 3})
        full, _ = self.assert_range_matches(d, 2, 3)
        # Not vacuous: the song's loudest kick lies outside the range and the
        # target is ducked inside it.
        self.assertGreater(dbfs(full["drums"][:BAR]) - dbfs(full["drums"][2 * BAR:3 * BAR]), 6.0)
        dry = self.render(self.song(loud={0, 1, 2, 3}, sidechain=None, name="Dry"), "dry")
        self.assertGreater(dbfs(dry["tone"][2 * BAR:3 * BAR] - full["tone"][2 * BAR:3 * BAR]), -60.0)

    def test_loud_key_after_the_window(self):
        self.assert_range_matches(self.song(loud={12, 13, 14, 15}), 1, 2)

    def test_without_preroll_the_target_still_ducks_like_the_song(self):
        d = self.song(loud={0, 1, 2, 3})
        full = self.render(d, "full")
        part = self.render(d, "range", start_bar=2, end_bar=3)
        np.testing.assert_array_equal(part["tone"], full["tone"][2 * BAR:3 * BAR])

    def test_even_key_control(self):
        self.assert_range_matches(self.song(loud=set(range(16))), 2, 3)

    def test_other_tracks_and_returns_keep_range_precision(self):
        d = self.song(loud={0, 1, 2, 3})
        full, part = self.assert_range_matches(d, 2, 3)
        for name in ("synth", "room"):
            self.assertLess(dbfs(part[name] - full[name][2 * BAR:3 * BAR]), PARITY_DBFS, name)

    def test_inactive_key_does_not_duck(self):
        d = self.song(loud={0, 1, 2, 3})
        project.update_track(d, "drums", mute=True)
        full, _ = self.assert_range_matches(d, 2, 3, exact=("tone",))
        dry = self.render(self.song(loud={0, 1, 2, 3}, sidechain=None, name="Dry"), "dry")
        np.testing.assert_array_equal(full["tone"], dry["tone"])

    def test_audio_key_clip_in_beats_or_seconds(self):
        for timebase in ("beats", "seconds"):
            with self.subTest(timebase=timebase):
                d = self.song(loud=set(), name=f"Audio {timebase}")
                n = int(9.6 * S)
                take = np.zeros((n, 2), dtype=np.float32)
                t = np.arange(int(0.2 * S)) / S
                hit = (np.sin(2 * np.pi * 60 * t) * np.exp(-25 * t)).astype(np.float32)[:, None]
                for b in range(16):
                    at = int(b * 0.6 * S)
                    take[at : at + len(hit)] += (0.9 if b < 4 else 0.25) * hit
                sf.write(str(d / "stems/kick.wav"), take, S, subtype="FLOAT")
                timing = {"timebase": "beats", "source_bpm": 100.0} if timebase == "beats" else {}
                project.add_track(
                    d, "drums", "stem", "stems/kick.wav", clips=[{"start_bar": 0.0}],
                    sends={"room": -18.0}, overwrite=True, **timing,
                )
                self.assertEqual(project.load_song(d)["master"]["sidechain"], SIDECHAIN)
                self.assert_range_matches(d, 2, 3)

    def test_meter_edit_moves_key_automation_in_the_cached_follower(self):
        d = self.song(loud={0, 1, 2, 3})
        project.update_track(d, "drums", automation={"gain_db": [[0.0, -24.0], [2.0, 0.0]]})
        self.assert_range_matches(d, 2, 3)
        # Same timeline in 2/4: the automation points land at other samples.
        song = project.load_song(d)
        song["time_signature"], song["bars"] = [2, 4], 8
        project.save_song(d, song)
        full = self.render(d, "full")
        part = self.render(d, "range", start_bar=4, end_bar=6, preroll_s=2.0)
        np.testing.assert_array_equal(part["tone"], full["tone"][2 * BAR:3 * BAR])

    def test_key_edits_rerender_and_repeat_previews_reuse_the_cache(self):
        d = self.song(loud={0, 1, 2, 3})
        self.assert_range_matches(d, 2, 3)
        calls = []
        real = daw._render_raw_track

        def counting(song_dir, track, *args, **kwargs):
            calls.append(track["source"])
            return real(song_dir, track, *args, **kwargs)

        with patch.object(daw, "_render_raw_track", counting):
            self.assert_range_matches(d, 2, 3)
            self.assertEqual(calls, [])
            # Mixer and follower edits re-use the raw key but not its follower.
            project.update_track(d, "drums", automation={"gain_db": [[0.0, -24.0], [2.0, 0.0]]})
            self.assert_range_matches(d, 2, 3)
            song = project.load_song(d)
            song["master"]["sidechain"] = dict(SIDECHAIN, release_ms=400)
            project.save_song(d, song)
            self.assert_range_matches(d, 2, 3)
            self.assertEqual(calls, [])
            # Move the loud kicks after the window: only the key track renders
            # again, once for its window and once over the song, which the
            # full render then reads from the cache.
            midi_ops.from_json({"bpm": 120, "notes": kicks({12, 13, 14, 15})}, d / "midi/drums.mid")
            self.assert_range_matches(d, 2, 3)
        self.assertEqual(calls, ["midi/drums.mid", "midi/drums.mid"])


if __name__ == "__main__":
    unittest.main()
