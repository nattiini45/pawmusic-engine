"""Built-in tools printed around older effects and plug-ins hear the song's tempo, metre and automation."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
sys.path.insert(0, str(ROOT / "integrations" / "minimax-code" / "miniapp" / "node"))
import daw
import live_returns
import project

S = daw.S
CLICK = 100
# A 1/4-note echo and nothing else; an older effect that changes nothing stands for any plug-in.
DELAY = {"fx": "paw:delay", "id": "d", "auto_level": False, "params": {"amount_db": 0, "dry": False}}
TRIM = {"fx": "paw:trim", "id": "t"}
OLD = {"fx": "Gain", "gain_db": 0.0}


class Songs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name in ("current_branch", "current_commit"):
            mock = patch.object(project, name, return_value="test")
            mock.start()
            self.addCleanup(mock.stop)
        self.count = 0

    def song(self, bpm=120.0, ts=(4, 4), bars=6, track=(), bus=(), master=(), lanes=None, old=False, length=8):
        """A click on one track; `lanes` maps 'track', 'return' or 'master' to automation lanes."""
        self.count += 1
        root = self.dir / str(self.count)
        project.init_song(root, name="Made up", bpm=bpm, bars=bars)
        song = project.load_song(root)
        song["time_signature"] = list(ts)
        if old:
            song.pop("sound", None)
        audio = np.zeros((length * S, 2), np.float32)
        audio[CLICK] = 0.5
        (root / "stems").mkdir(exist_ok=True)
        sf.write(str(root / "stems" / "a.wav"), audio, S, subtype="FLOAT")
        a = {"id": "a", "kind": "stem", "source": "stems/a.wav", "gain_db": 0.0, "sends": {"r": 0.0} if bus else {},
             "fx": list(track)}
        song["tracks"] = {"a": a}
        song["returns"] = {"r": {"gain_db": 0.0, "chain": list(bus)}} if bus else {}
        song["master"].update(ceiling_db=None, fx=list(master))
        for where, value in (lanes or {}).items():
            holder = a if where == "track" else song["returns"]["r"] if where == "return" else song["master"]
            holder["automation"] = {"fx": value}
        (root / "song.json").write_text(json.dumps(song), encoding="utf-8")
        return root

    def render(self, root, **kw):
        receipt = daw.render_song(root, encode_flac=False, measure_loudness=False, **kw)
        return receipt, sf.read(receipt["master_wav"], dtype="float32", always_2d=True)[0]

    def echo(self, audio):
        level = np.abs(audio).max(1).copy()
        level[: CLICK + 200] = 0
        hits = np.flatnonzero(level > max(level.max() * 0.6, 1e-4))
        return None if not len(hits) else (int(hits[0]) - CLICK) / S


class Tempo(Songs):
    PLACES = {
        "track: delay, old": dict(track=[DELAY, OLD]),
        "track: old, delay": dict(track=[OLD, DELAY]),
        "return: delay, old": dict(bus=[DELAY, OLD]),
        "return: old, delay": dict(bus=[OLD, DELAY]),
        "return: delay only, old effect on the master": dict(bus=[DELAY], master=[OLD]),
        "master: old, delay": dict(master=[OLD, DELAY]),
        "master: delay, old": dict(master=[DELAY, OLD]),
        "all built-in return": dict(bus=[DELAY]),
        "all built-in master": dict(master=[DELAY]),
    }

    def test_every_printed_path_echoes_at_the_songs_tempo_and_metre(self):
        for bpm, ts in ((93.0, (4, 4)), (120.0, (3, 4)), (174.0, (7, 8))):
            for place, chains in self.PLACES.items():
                with self.subTest(bpm=bpm, ts=ts, place=place):
                    _, audio = self.render(self.song(bpm, ts, **chains))
                    self.assertAlmostEqual(self.echo(audio), 60.0 / bpm, delta=2 / S)

    def test_an_old_song_keeps_what_it_printed_before(self):
        # Before revision 2 returns and the master heard 0.25 s quarters, and 3/4 tracks three quarters of them.
        _, audio = self.render(self.song(93.0, bus=[DELAY, OLD], old=True))
        self.assertAlmostEqual(self.echo(audio), 0.25, delta=2 / S)
        _, audio = self.render(self.song(120.0, (3, 4), track=[DELAY, OLD], old=True))
        self.assertAlmostEqual(self.echo(audio), 0.375, delta=2 / S)

    def test_a_tool_put_on_an_old_song_hears_the_songs_tempo(self):
        _, audio = self.render(self.song(93.0, bus=[dict(DELAY, sound=project.EXPORT_SOUND), OLD], old=True))
        self.assertAlmostEqual(self.echo(audio), 60.0 / 93.0, delta=2 / S)

    def test_live_measures_a_return_at_the_songs_tempo(self):
        root = self.song(93.0, bus=[DELAY, OLD], master=[OLD])
        kept = live_returns.describe(root, "studio")
        self.assertEqual(kept["errors"], {})
        response, _ = sf.read(str(root / ".paw_cache" / kept["buses"]["r"]["file"]), dtype="float32", always_2d=True)
        first = int(np.flatnonzero(np.abs(response).max(1) > 0.1)[0])
        self.assertAlmostEqual(first / S, 60.0 / 93.0, delta=2 / S)


class Automation(Songs):
    # The tool's trim held at -40 dB over the whole song.
    LANE = [{"stage": 0, "tool": "t", "param": "gain_db", "points": [[0, -40.0], [6, -40.0]]}]

    def level(self, audio):
        return 20 * np.log10(np.abs(audio[CLICK - 50 : CLICK + 100]).max() / 0.5)

    def test_built_in_automation_is_heard_on_every_printed_path(self):
        for where, chains in (("track", dict(track=[TRIM, OLD])), ("return", dict(bus=[TRIM, OLD])),
                              ("master", dict(master=[TRIM, OLD]))):
            with self.subTest(where=where):
                root = self.song(lanes={where: self.LANE}, **chains)
                _, audio = self.render(root)
                if where == "return":
                    # The dry click plus the return at -40 dB.
                    self.assertAlmostEqual(np.abs(audio[CLICK]).max(), 0.5 * (1 + 10 ** -2), places=5)
                else:
                    self.assertAlmostEqual(self.level(audio), -40.0, delta=0.05)

    def test_live_prints_a_return_whose_tools_are_automated(self):
        root = self.song(bus=[TRIM, OLD], master=[OLD], lanes={"return": self.LANE})
        kept = live_returns.describe(root, "studio")
        self.assertIn("printed", kept["buses"]["r"])

    def test_a_range_of_a_printed_master_is_the_same_bars_of_the_song(self):
        ramp = [{"stage": 0, "tool": "t", "param": "gain_db", "points": [[0, -40.0], [6, 0.0]]}]
        root = self.song(master=[TRIM, OLD], lanes={"master": ramp}, length=12)
        rng = np.random.default_rng(1)
        sf.write(str(root / "stems" / "a.wav"), rng.uniform(-0.3, 0.3, (12 * S, 2)).astype("f4"), S, subtype="FLOAT")
        _, whole = self.render(root, tag="whole")
        receipt, part = self.render(root, tag="part", start_bar=3, end_bar=4)
        start = receipt["range"]["start_frame"]
        worst = np.abs(part - whole[start : start + len(part)]).max(axis=1)
        self.assertLess(worst.max(), 1e-4, f"worst sample at frame {start + int(worst.argmax())}")


class StemKey(Songs):
    def test_changing_the_metre_prints_the_stem_again(self):
        root = self.song(bpm=120.0, ts=(4, 4), bars=3, track=[DELAY, OLD], length=8)
        self.render(root)
        song = project.load_song(root)
        song["time_signature"], song["bars"] = [3, 4], 4  # as long, as many seconds
        (root / "song.json").write_text(json.dumps(song), encoding="utf-8")
        receipt, again = self.render(root)
        self.assertEqual(receipt["cached_tracks"], [])
        _, fresh = self.render(root, use_cache=False, tag="fresh")
        np.testing.assert_array_equal(again, fresh)


if __name__ == "__main__":
    unittest.main()
