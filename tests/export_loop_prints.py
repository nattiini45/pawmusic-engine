"""A loop export plays an instrument once for all clips that hear the same notes, with the same samples."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mido
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import daw
import project

S = daw.S
TPB = 480


class PrintTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("current_branch", "current_commit"):
            mock = patch.object(project, name, return_value="test")
            mock.start()
            self.addCleanup(mock.stop)
        self.count = 0

    def song(self, notes, clips, past_end="cut"):
        """Four bars at 120 BPM, looped, with a MIDI file of [(beat, beats, pitch)] placed by `clips`."""
        self.count += 1
        d = self.root / f"s{self.count}"
        project.init_song(d, name="Loop", bpm=120.0, bars=4)
        mid = mido.MidiFile(ticks_per_beat=TPB)
        track = mido.MidiTrack()
        mid.tracks.append(track)
        events = sorted([(int(a * TPB), "note_on", p) for a, _l, p in notes]
                        + [(int((a + l) * TPB), "note_off", p) for a, l, p in notes], key=lambda e: (e[0], e[1] == "note_on"))
        at = 0
        for tick, kind, pitch in events:
            track.append(mido.Message(kind, note=pitch, velocity=90, time=tick - at))
            at = tick
        mid.save(str(d / "midi" / "lead.mid"))
        project.add_track(d, "lead", "midi", "midi/lead.mid", clips=[{"start_bar": bar} for bar in clips])
        song = project.load_song(d)
        song["loop"] = {"enabled": True, "start_bar": 0, "end_bar": 4, "tail_wrap_s": 1.0, "past_end": past_end}
        project.save_song(d, song)
        return d

    def raw(self, d, cut):
        """The track's print for the loop export, and how often the instrument played."""
        song = project.load_song(d)
        with patch.object(daw, "render_builtin_synth", wraps=daw.render_builtin_synth) as played:
            out = daw._render_raw_track(d, song["tracks"]["lead"], 120.0, 2.0, 9 * S, loop_end=8 * S, cut=cut)
        return out, played.call_count

    def each_alone(self, d, cut):
        """What printing every clip by itself gives, summed in the clips' order."""
        track = project.load_song(d)["tracks"]["lead"]
        out = np.zeros((9 * S, 2), dtype=np.float32)
        for clip in track["clips"]:
            out += daw._render_raw_track(d, dict(track, clips=[clip]), 120.0, 2.0, 9 * S, loop_end=8 * S, cut=cut)
        return out

    def check(self, notes, clips, prints, cut=True):
        d = self.song(notes, clips, "cut" if cut else "ring")
        out, played = self.raw(d, cut)
        self.assertGreater(float(np.abs(out).max()), 0.05)
        np.testing.assert_array_equal(out, self.each_alone(d, cut))
        self.assertEqual(played, prints)

    def test_a_repeated_pattern_plays_once(self):
        pattern = [(0, 0.5, 60), (1, 0.5, 64), (2, 0.5, 67)]
        self.check(pattern, [0, 1, 2, 3], 1)
        self.check(pattern, [0, 1, 2, 3], 1, cut=False)

    def test_a_clip_whose_loop_end_takes_notes_away_prints_its_own(self):
        long = [(beat, 0.5, 60 + beat % 5) for beat in range(12)]  # three bars
        self.check(long, [0, 1, 2, 3], 3)

    def test_a_note_cut_at_the_loop_end_prints_its_own(self):
        held = [(0, 6, 60)]  # a bar and a half
        self.check(held, [0, 1, 3], 2)
        self.check(held, [0, 1, 3], 1, cut=False)


if __name__ == "__main__":
    unittest.main()
