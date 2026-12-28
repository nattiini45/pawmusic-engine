"""Synthetic version and history regression checks. Never opens a real song."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import sys
import json

import soundfile as sf
import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import classic_fx
import daw
import project
import remote
import midi_ops
import versions


def verify(root):
    project.init_song(root, bars=1)
    song = project.load_song(root)
    song["master"].update(ceiling_db=None, tail_pad_s=0)
    project.save_song(root, song)
    source = root / "stems/test.wav"
    samples = np.sin(np.arange(48000) * 0.1) * 0.2
    sf.write(source, samples, 48000, subtype="FLOAT")
    track = project.add_track(root, "test", "stem", str(source))
    assert track["source"] == "stems/test.wav"
    assert project.update_track(root, "test", source=str(source))["source"] == track["source"]
    with project.edit_transaction(root, "two notes"):
        (root / "midi/a.mid").write_bytes(b"a")
        project.record_state(root, "temporary")
        (root / "midi/b.mid").write_bytes(b"b")
    project.undo(root)
    assert not list((root / "midi").glob("*.mid"))
    project.redo(root)
    assert len(list((root / "midi").glob("*.mid"))) == 2

    class Worker:
        level = .5

        def upload_file(self, path):
            return {"upload_id": "stub"}

        def run_job(self, **kw):
            return {"artifacts": [{"artifact_id": "test"}], "engine": "stub",
                    "license": "stub", "commercial_ok": True, "job_id": "test"}

        def download_artifact(self, key, path):
            sf.write(path, samples * self.level, 48000, subtype="FLOAT")
            return {"sha256": project.file_sha256(path)}

    old = source.read_bytes()
    def played():
        return root / project.load_song(root)["tracks"]["test"]["source"]

    remote.remote_repaint(Worker(), root, "test", 0, 1, "quieter")
    painted = played()
    new = painted.read_bytes()
    assert painted != source and new != old and source.read_bytes() == old
    project.undo(root)
    assert played() == source and source.read_bytes() == old
    project.redo(root)
    assert played() == painted and painted.read_bytes() == new
    assert project.verify_locks(root) == []
    other = Worker()
    other.level = .25  # other audio than the repaint's, so it is another file
    generated = remote.remote_generate(other, root, "test", "new take", duration=1)
    take = root / generated["track"]["source"]
    assert take != painted and take.exists() and painted.read_bytes() == new
    project.undo(root)
    assert played() == painted
    assert painted.read_bytes() == new
    project.redo(root)
    assert root / project.load_song(root)["tracks"]["test"]["source"] == take
    project.undo(root)

    a = versions.save(root, "First pass")
    project.update_track(root, "test", gain_db=-6)
    b = versions.save(root, "Quieter")
    assert a["commit"] != b["commit"] and a["audio"] != b["audio"]
    before = (root / "song.json").read_bytes()
    head = project.current_commit(root)
    project.update_track(root, "test", gain_db=-12)
    dirty = (root / "song.json").read_bytes()
    working = versions.prepare(root, "current")
    assert working["audio"] not in (a["audio"], b["audio"])
    assert versions.prepare(root, a["commit"])["audio"] == a["audio"]
    assert project.current_commit(root) == head and (root / "song.json").read_bytes() == dirty
    try:
        project.restore_snapshot(root, a["commit"])
    except RuntimeError:
        pass
    else:
        raise AssertionError("restore accepted unsaved edits")
    project.undo(root)
    assert (root / "song.json").read_bytes() == before
    receipt = root / "renders/studio/render_receipt.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text("{}", encoding="utf-8")
    restored = project.restore_snapshot(root, a["commit"])
    assert restored["branch"] not in ("main", "HEAD")
    assert project.current_commit(root) == a["commit"]
    assert project._git(root, "rev-parse", "--short", "main").stdout.strip() == head
    assert versions.prepare(root, b["commit"])["audio"] == b["audio"]
    assert {a["commit"], b["commit"]} <= {x["commit"] for x in versions.list_versions(root)}
    assert versions.prepare(root, "current")["audio"] == a["audio"]
    assert len(list((root / ".pawmusic/objects").glob("*.wav"))) == 3
    settings = versions.comparison_state(root)
    assert settings["pins"] == [a["commit"], b["commit"]]
    assert settings.get("replay", False) is False, "replay stays off until chosen"
    assert sf.info(versions.audio_path(root, a["audio"])).frames == 96000
    legacy = project.load_song(root)
    legacy["tracks"]["test"]["source"] = str(painted)
    project.save_song(root, legacy)
    project.lock_track(root, "test")
    assert versions.save(root, "Legacy absolute")["audio"] == a["audio"]
    assert versions.prepare(root, "current")["audio"] == a["audio"]
    assert project.verify_locks(root) == ["test"]
    for bad in ["../song", "main", "studio", "a" * 63]:
        try:
            versions.audio_path(root, bad)
        except (ValueError, FileNotFoundError):
            continue
        raise AssertionError("unvalidated audio reference")


def missing(root):
    project.init_song(root, bars=1)
    path = root / "midi/bass.mid"
    midi_ops.write_midi(midi_ops.MidiDocument(960, 120, (4, 4), [midi_ops.Note(0, 1, 45, 80)], []), path)
    notes = path.read_bytes()
    project.add_track(root, "bass", "midi", "midi/bass.mid")
    # Simulate opening a project saved on another machine.
    legacy = project.load_song(root)
    legacy["tracks"]["bass"]["engine"] = {"type": "vst3", "path": str(root / "absent.vst3")}
    project.save_song(root, legacy)
    snap = versions.save(root, "Missing instrument")
    assert snap["partial"] and snap["failed"] == ["bass"] and snap["warning"]
    assert not list((root / ".pawmusic/versions").glob("*.json"))
    assert (sf.read(versions.audio_path(root, snap["audio"]))[0] == 0).all()
    fork = project.restore_snapshot(root, snap["commit"])
    assert fork["branch"] != "main"
    issue, = versions.missing_instruments(project.load_song(root))
    assert issue["suggested"] == {"type": "synth", "name": "sub_bass"}
    project.update_track(root, "bass", engine=issue["suggested"])
    assert not versions.prepare(root, "current")["partial"]
    assert path.read_bytes() == notes
    main = json.loads(project._git(root, "show", "main:song.json").stdout)
    assert main["tracks"]["bass"]["engine"]["type"] == "vst3"


def bundles(root):
    """A host that validates VST3 bundle folders is asked to, so a valid bundle is never reported missing."""
    (root / "Synth.vst3" / "Contents").mkdir(parents=True)
    song = {"tracks": {"lead": {"kind": "midi", "engine": {"type": "vst3", "path": str(root / "Synth.vst3")}}}}
    original = versions.plugin_paths.trusted_file

    def bundle_host(value, kind, bundle=False):
        path = Path(value)
        if path.is_dir() and not bundle:
            raise ValueError("Expected a regular .vst3 file.")
        return path

    try:
        versions.plugin_paths.trusted_file = bundle_host
        assert versions.missing_instruments(song) == []
        versions.plugin_paths.trusted_file = lambda value, kind: original(value, kind)
        assert [item["track"] for item in versions.missing_instruments(song)] == ["lead"]
    finally:
        versions.plugin_paths.trusted_file = original


def restore_routing(root):
    """Restore writes what compare plays, and archived locks with legacy absolute sources still verify."""
    project.init_song(root, bars=1)
    _notes(root / "midi/keys.mid", [60, 64, 67, 72])
    project.add_track(root, "keys", "midi", "midi/keys.mid", sends={"room": -10.0})
    roomy = versions.save_tracks(root, ["keys"], "Roomy keys")
    song = project.load_song(root)
    song["returns"].pop("room")
    song["tracks"]["keys"]["sends"] = {}
    project.save_song(root, song)
    heard = versions.prepare_pane(root, roomy["ref"], None, "mix")
    done = versions.restore_scope(root, roomy["ref"], ["keys"])
    restored = project.load_song(root)["tracks"]["keys"]
    assert set(restored.get("sends") or {}) <= set(project.load_song(root)["returns"]), restored
    assert any("room" in w for w in done["warnings"]) and any("room" in w for w in heard["warnings"]), done

    legacy = project.load_song(root)
    legacy["tracks"]["keys"]["source"] = str((root / "midi/keys.mid").resolve())
    project.save_song(root, legacy)
    project.lock_track(root, "keys")
    archived = versions.save(root, "Locked legacy keys")["commit"]
    project.unlock_track(root, "keys")
    _notes(root / "midi/keys.mid", [48, 50, 52, 53])
    versions.restore_scope(root, archived, ["keys"])
    assert midi_ops.read_midi(root / project.load_song(root)["tracks"]["keys"]["source"]).notes[0].pitch == 60


def restore_automated_routing(root):
    """A send that exists only as automation is dropped too once its return is gone."""
    project.init_song(root, bars=1)
    _notes(root / "midi/keys.mid", [60, 64, 67, 72])
    project.add_track(root, "keys", "midi", "midi/keys.mid")
    song = project.load_song(root)
    song["tracks"]["keys"]["automation"] = {"sends": {"room": [[0, -10.0]]}}
    project.save_song(root, song)
    saved = versions.save_tracks(root, ["keys"], "Automated room")
    song = project.load_song(root)
    song["returns"].pop("room")
    song["tracks"]["keys"].pop("automation")
    project.save_song(root, song)
    heard = versions.prepare_pane(root, saved["ref"], None, "mix")
    done = versions.restore_scope(root, saved["ref"], ["keys"])
    restored = project.load_song(root)["tracks"]["keys"]
    assert not (restored.get("automation") or {}).get("sends"), restored
    assert any("room" in w for w in done["warnings"]) and any("room" in w for w in heard["warnings"]), done


def snapshot_checkout(root):
    """Checking out a track snapshot is refused and leaves the song as it was."""
    project.init_song(root, bars=1)
    _notes(root / "midi/keys.mid", [60, 64, 67, 72])
    project.add_track(root, "keys", "midi", "midi/keys.mid")
    versions.save(root, "Base")
    part = versions.save_tracks(root, ["keys"], "Part")["ref"]
    before = _session(root)
    for ref in (part, "refs/pawmusic/snapshots/keys"):
        try:
            project.checkout(root, ref)
        except ValueError as exc:
            assert "song.json" in str(exc), exc
        else:
            raise AssertionError(f"checked out {ref}")
    assert (root / "song.json").is_file() and _session(root) == before
    project.checkout(root, "main")


def rewritten_midi_comes_back(root):
    """A MIDI file rewritten where it is comes back byte for byte, from undo and from a snapshot."""
    project.init_song(root, bars=1)
    path = root / "midi/bass.mid"
    _notes(path, [36, 38])
    project.add_track(root, "bass", "midi", "midi/bass.mid")
    old = path.read_bytes()
    saved = versions.save(root, "First take")["commit"]
    with project.edit_transaction(root, "Transpose"):
        midi_ops.transpose_midi(path, path, 2)
    new = path.read_bytes()
    assert new != old
    project.undo(root)
    assert path.read_bytes() == old
    project.redo(root)
    assert path.read_bytes() == new
    versions.restore_scope(root, saved, ["bass"])
    assert (root / project.load_song(root)["tracks"]["bass"]["source"]).read_bytes() == old
    project.undo(root)
    assert path.read_bytes() == new


def restore_unjournaled_source(root):
    """A source the undo history does not record is restored beside the newer file, never over it."""
    project.init_song(root, bars=1)
    job = root / "midi/lead.json"
    old, new = ('{"notes": [[0.2, %d, 0.5, 100, 40, 0]]}' % key for key in (72, 74))
    job.write_text(old, encoding="utf-8")
    project.add_track(root, "lead", "midi", "midi/lead.json", engine={"type": "guitar"})
    saved = versions.save(root, "Old take")["commit"]
    job.write_text(new, encoding="utf-8")
    versions.restore_scope(root, saved, ["lead"])
    restored = root / project.load_song(root)["tracks"]["lead"]["source"]
    assert restored != job and restored.read_text(encoding="utf-8") == old
    project.undo(root)
    assert project.load_song(root)["tracks"]["lead"]["source"] == "midi/lead.json"
    assert job.read_text(encoding="utf-8") == new


def restore_shared_source(root):
    """A file another track names differently is never written over, locked or not."""
    for kind, rel in (("midi", "midi/shared.mid"), ("stem", "takes/shared.wav")):
        for alias in ("absolute", "dotted"):
            song = root / f"{kind}-{alias}"
            project.init_song(song, bars=1)
            source = song / rel
            source.parent.mkdir(parents=True, exist_ok=True)

            def take(pitch):
                if kind == "midi":
                    _notes(source, [pitch])
                else:
                    sf.write(source, np.sin(np.arange(48000) * pitch / 1000), 48000)

            take(60)
            project.add_track(song, "a", kind, rel)
            project.add_track(song, "b", kind, rel)
            saved = versions.save(song, "Old take")["commit"]
            take(48)
            changed = project.load_song(song)
            changed["tracks"]["b"]["source"] = str(source) if alias == "absolute" else f"./{rel}"
            project.save_song(song, changed)
            project.lock_track(song, "b")
            kept = source.read_bytes()
            versions.restore_scope(song, saved, ["a"])
            assert source.read_bytes() == kept, (kind, alias)
            assert project.load_song(song)["tracks"]["a"]["source"] != rel, (kind, alias)


def restore_missing_source(root):
    """A deleted source is recovered from the snapshot, and the step can be undone and redone."""
    for kind, rel in (("midi", "midi/gone.mid"), ("stem", "takes/gone.wav")):
        song = root / kind
        project.init_song(song, bars=1)
        source = song / rel
        source.parent.mkdir(parents=True, exist_ok=True)
        if kind == "midi":
            _notes(source, [60])
        else:
            sf.write(source, np.sin(np.arange(48000) * 0.06), 48000)
        project.add_track(song, "a", kind, rel)
        saved = versions.save(song, "Old take")["commit"]
        old = source.read_bytes()
        source.unlink()
        versions.restore_scope(song, saved, ["a"])
        restored = lambda: (song / project.load_song(song)["tracks"]["a"]["source"]).read_bytes()
        assert restored() == old, kind
        project.undo(song)
        project.redo(song)
        assert restored() == old, kind


SNAPSHOT = """
import sys
sys.path.insert(0, sys.argv[1])
import versions
print(versions.save_tracks(sys.argv[2], ["a"], "during a restore")["ref"])
"""


def snapshot_during_restore(root):
    """A snapshot another process saves while a restore is halfway records one state, never a mix."""
    project.init_song(root, bars=1)
    _notes(root / "midi/a.mid", [60])
    project.add_track(root, "a", "midi", "midi/a.mid", gain_db=-3.0)
    old = versions.save_tracks(root, ["a"], "old take")["ref"]
    _notes(root / "midi/a.mid", [72])
    song = project.load_song(root)
    song["tracks"]["a"]["gain_db"] = -12.0
    project.save_song(root, song)
    real, running = project.save_song, []

    def halfway(*args, **kwargs):
        running.append(subprocess.Popen(
            [sys.executable, "-B", "-c", SNAPSHOT, str(Path(project.__file__).parent), str(root)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        try:
            running[0].wait(timeout=5)  # it may only finish here if it does not wait for the restore
        except subprocess.TimeoutExpired:
            pass
        return real(*args, **kwargs)

    project.save_song = halfway
    try:
        versions.restore_scope(root, old, ["a"])
    finally:
        project.save_song = real
    out, err = running[0].communicate(timeout=60)
    assert running[0].returncode == 0, err
    ref = out.strip()
    show = lambda path: subprocess.run(["git", "-C", str(root), "show", f"{ref}:{path}"],
                                       capture_output=True, check=True).stdout
    assert show("midi/a.mid") == (root / "midi/a.mid").read_bytes(), "the snapshot holds the restored notes"
    assert json.loads(show(versions.TRACK_SONG))["tracks"]["a"]["gain_db"] == -3.0, "and the restored fader"


def restore_beside_a_sibling(root):
    """A track that shared its origin with another when saved comes back beside it, never over it."""
    project.init_song(root, bars=1)
    _notes(root / "midi/a.mid", [60, 62])
    for tid, gain in (("a", -3.0), ("b", -9.0)):
        project.add_track(root, tid, "midi", "midi/a.mid", gain_db=gain)
    song = project.load_song(root)
    song["tracks"]["b"]["provenance"] = song["tracks"]["a"]["provenance"]
    project.save_song(root, song)
    saved = versions.save_tracks(root, ["a"], "the first")["ref"]
    project.remove_track(root, "a")
    kept = project.load_song(root)["tracks"]["b"]
    done = versions.restore_scope(root, saved, ["a"])
    assert done["restored"][0]["match"] == "added", done
    tracks = project.load_song(root)["tracks"]
    assert tracks["b"] == kept and tracks["a"]["gain_db"] == -3.0, tracks


def restore_keeps_lock_checks_inside(root):
    """A locked track whose name is a path is checked without writing outside the scratch folder."""
    project.init_song(root, bars=1)
    _notes(root / "midi/a.mid", [60])
    project.add_track(root, "a", "midi", "midi/a.mid")
    song = project.load_song(root)
    track = dict(song["tracks"].pop("a"), id="../../escape", locked=True)
    track["lock_sha256"] = project.compute_track_lock_sha256(root, track)
    song["tracks"]["../../escape"] = track
    project.save_song(root, song)
    saved = versions.save_tracks(root, ["../../escape"], "locked")["ref"]
    song["tracks"]["../../escape"]["locked"] = False
    project.save_song(root, song)
    versions.restore_scope(root, saved, ["../../escape"])
    assert not (root / "escape").exists(), "the lock check wrote outside its folder"


def panes_keep_the_song(root):
    """What the current mix plays, how a name with a comma lists, and an unrelated file named like the manifest."""
    project.init_song(root, bars=1)
    _notes(root / "midi/a.mid", [60])
    _notes(root / "midi/b.mid", [48])
    for tid, source in (("bass, low", "midi/a.mid"), ("keys", "midi/b.mid")):
        project.add_track(root, tid, "midi", source)
    part = versions.prepare_pane(root, "current", ["keys"], "mix")
    assert {lane["id"]: lane["match"] for lane in part["lanes"]} == {"keys": "same", "bass, low": "current"}, part
    assert part["audio"] == versions.prepare_pane(root, "current", None, "mix")["audio"]
    versions.save_tracks(root, ["bass, low"], "low")
    listed = versions.list_snapshots(root)["snapshots"]
    assert [i["tracks"] for i in listed if i["scope"] == "tracks"] == [["bass, low"]], listed
    (root / "snapshot.json").write_text("{}", encoding="utf-8")
    saved = versions.save(root, "with a file of that name")["commit"]
    heard = versions.prepare_pane(root, saved, ["keys"], "solo")
    assert [lane["id"] for lane in heard["lanes"]] == ["keys"], heard


def restore_names_apart_in_any_case(root):
    """Two recordings whose names differ only in case never restore onto one file name."""
    project.init_song(root, bars=1)
    for tid, name, level in (("one", "Loop", 0.2), ("two", "loop", 0.4)):
        sf.write(root / f"takes/{name}.wav", np.full(4800, level), 48000, subtype="FLOAT")
        project.add_track(root, tid, "stem", f"takes/{name}.wav")
    saved = versions.save_tracks(root, ["one", "two"], "both")["ref"]
    for name in ("Loop", "loop"):
        sf.write(root / f"takes/{name}.wav", np.zeros(4800), 48000, subtype="FLOAT")
    done = versions.restore_scope(root, saved, ["one", "two"])
    places = [item["source"].casefold() for item in done["restored"]]
    assert len(set(places)) == 2, done


def pane_outside_file(root):
    """A saved whole song is rendered again when a file it reads outside the song changes."""
    project.init_song(root, bars=1)
    tone = np.sin(np.arange(96000) * 0.06)
    outside = root.parent / f"{root.name}-ref.wav"
    sf.write(outside, 0.5 * tone, 48000, subtype="FLOAT")
    sf.write(root / "stems/tone.wav", 0.2 * tone, 48000, subtype="FLOAT")
    project.add_track(root, "tone", "stem", "stems/tone.wav")
    song = project.load_song(root)
    song["master"]["reference"] = {"path": str(outside), "match": ["rms"], "amount": 1.0}
    project.save_song(root, song)
    saved = versions.save(root, "with a reference")["commit"]
    first = versions.prepare_pane(root, saved)["audio"]
    sf.write(outside, 0.05 * tone, 48000, subtype="FLOAT")
    assert versions.prepare_pane(root, saved)["audio"] != first


def snapshot_listing(root):
    """A scope line written as a comma list still reads, and a name cannot add lines of its own."""
    project.init_song(root, bars=1)
    _notes(root / "midi/a.mid", [60])
    project.add_track(root, "a", "midi", "midi/a.mid")
    versions.save_tracks(root, ["a"], "forged", name="x\nPaw-Scope: nope")
    ref = project._git(root, "for-each-ref", "--format=%(refname)", versions.SNAPSHOT_REFS).stdout.strip()
    old = project._git(root, "commit-tree", ref + "^{tree}", "-m", "old form\n\nPaw-Scope: a,b\nPaw-Revision: 1").stdout.strip()
    project._git(root, "update-ref", versions.SNAPSHOT_REFS + "old", old)
    scopes = sorted(i["tracks"] for i in versions.list_snapshots(root)["snapshots"] if i["scope"] == "tracks")
    assert scopes == [["a"], ["a", "b"]], scopes


def restore_keeps_a_newer_recording(root):
    """A restored recording lands beside the newer one, which stays byte for byte, cache or no cache."""
    project.init_song(root, bars=1)
    take = root / "takes/voice.wav"
    sf.write(take, np.sin(np.arange(48000) * 0.06), 48000)
    project.add_track(root, "voice", "stem", "takes/voice.wav")
    saved = versions.save(root, "First take")["commit"]
    old = take.read_bytes()
    sf.write(take, np.sin(np.arange(48000) * 0.09), 48000)
    newer = take.read_bytes()
    versions.restore_scope(root, saved, ["voice"])
    now = root / project.load_song(root)["tracks"]["voice"]["source"]
    assert now != take and now.read_bytes() == old and take.read_bytes() == newer
    shutil.rmtree(root / ".paw_cache")
    assert take.read_bytes() == newer


def pane_of_a_selection(root):
    """A recording another track has lost does not stop the selected tracks from being heard."""
    project.init_song(root, bars=1)
    _notes(root / "midi/keys.mid", [60])
    project.add_track(root, "keys", "midi", "midi/keys.mid")
    sf.write(root / "takes/gone.wav", np.zeros(4800), 48000)
    project.add_track(root, "gone", "stem", "takes/gone.wav")
    (root / "takes/gone.wav").unlink()
    heard = versions.prepare_pane(root, "current", ["keys"])
    assert [lane["id"] for lane in heard["lanes"]] == ["keys"] and not heard["partial"], heard


def restore_twice(root):
    """Restoring the same recording again adds no file, and a renamed track is still found."""
    project.init_song(root, bars=1)
    take = root / "takes/voice.wav"
    sf.write(take, np.sin(np.arange(48000) * 0.06), 48000)
    project.add_track(root, "Voice", "stem", "takes/voice.wav")
    saved = versions.save_tracks(root, ["Voice"], "first")["ref"]
    song = project.load_song(root)
    song["tracks"] = {"Lead": dict(song["tracks"]["Voice"], id="Lead")}
    project.save_song(root, song)
    sf.write(take, np.sin(np.arange(48000) * 0.09), 48000)
    versions.restore_scope(root=root, ref=saved, tracks=["Voice"])
    after = sorted((root / "takes").rglob("*.wav"))
    again = versions.restore_scope(root, saved, ["Voice"])
    assert set(project.load_song(root)["tracks"]) == {"Lead"} and again["restored"][0]["track"] == "Lead", again
    assert again["undo"] is False and sorted((root / "takes").rglob("*.wav")) == after, again


def relocated_siblings(root):
    """A track restored into a new file still counts as sharing its origin with the other."""
    project.init_song(root, bars=1)
    take = root / "takes/voice.wav"
    sf.write(take, np.sin(np.arange(48000) * 0.06), 48000)
    project.add_track(root, "A", "stem", "takes/voice.wav")
    song = project.load_song(root)
    song["tracks"]["B"] = dict(song["tracks"]["A"], id="B")
    project.save_song(root, song)
    first = versions.save_tracks(root, ["A"], "first")["ref"]
    sf.write(take, np.sin(np.arange(48000) * 0.09), 48000)
    versions.restore_scope(root, first, ["A"])
    second = versions.save_tracks(root, ["A"], "second")["ref"]
    song = project.load_song(root)
    del song["tracks"]["A"]
    project.save_song(root, song)
    versions.restore_scope(root, second, ["A"])
    tracks = project.load_song(root)["tracks"]
    assert set(tracks) == {"A", "B"} and tracks["B"] == dict(song["tracks"]["B"]), tracks


def numbered_beside_a_snapshot_name(root):
    """A number given to avoid a clash is never one the snapshot uses itself."""
    project.init_song(root, bars=1)
    for index, name in enumerate(("Voice", "voice-2")):
        sf.write(root / f"takes/{index}.wav", np.sin(np.arange(48000) * (0.06 + index / 100)), 48000)
        project.add_track(root, name, "stem", f"takes/{index}.wav")
    saved = versions.save_tracks(root, ["Voice", "voice-2"], "both")["ref"]
    song = project.load_song(root)
    song["tracks"] = {"voice": dict(song["tracks"]["Voice"], id="voice", source="takes/1.wav",
                                    provenance={"origin": "other"})}
    project.save_song(root, song)
    versions.restore_scope(root, saved, ["Voice", "voice-2"])
    once = project.load_song(root)["tracks"]
    again = versions.restore_scope(root, saved, ["Voice", "voice-2"])
    assert project.load_song(root)["tracks"] == once and again["undo"] is False, (once, again)


def pane_over_a_lost_recording(root):
    """A saved recording can be heard in the current mix while its working file is gone."""
    project.init_song(root, bars=1)
    _notes(root / "midi/keys.mid", [60])
    project.add_track(root, "keys", "midi", "midi/keys.mid")
    sf.write(root / "takes/voice.wav", 0.2 * np.sin(np.arange(48000) * 0.06), 48000)
    project.add_track(root, "voice", "stem", "takes/voice.wav")
    saved = versions.save_tracks(root, ["voice"], "first")["ref"]
    (root / "takes/voice.wav").unlink()
    heard = versions.prepare_pane(root, saved, None, "mix")
    assert {lane["id"] for lane in heard["lanes"]} == {"keys", "voice"} and not heard["partial"], heard
    song = project.load_song(root)
    song["tracks"]["voice"]["source"] = str((root / "takes/voice.wav").resolve())
    song["tracks"]["voice"].update(locked=True, lock_sha256="0" * 64)
    project.save_song(root, song)
    again = versions.prepare_pane(root, saved, None, "mix")
    assert {lane["id"] for lane in again["lanes"]} == {"keys", "voice"} and not again["partial"], again
    slow = versions.at_tempo(root, heard, heard["bpm"] / 2)
    assert abs(len(slow["peaks"]) - len(heard["peaks"])) <= 1 and slow["audio"] != heard["audio"], slow


def restore_undone_then_switch(root):
    """The recording an undone restore left behind blocks no switch and is not removed."""
    project.init_song(root, bars=1)
    take = root / "takes/voice.wav"
    sf.write(take, np.sin(np.arange(48000) * 0.06), 48000)
    project.add_track(root, "voice", "stem", "takes/voice.wav")
    saved = versions.save(root, "First take")["commit"]
    sf.write(take, np.sin(np.arange(48000) * 0.09), 48000)
    versions.save(root, "Second take")
    versions.restore_scope(root, saved, ["voice"])
    left = root / project.load_song(root)["tracks"]["voice"]["source"]
    project.undo(root)
    project.branch(root, "other")
    project.checkout(root, "main")
    assert left.is_file()
    (root / "takes/loose.wav").write_bytes(b"mine")
    try:
        project.checkout(root, "other")
    except RuntimeError:
        return
    raise AssertionError("switched over another untracked file")


def restore_of_what_is_there(root):
    """A restore that changes nothing offers no Undo."""
    project.init_song(root, bars=1)
    _notes(root / "midi/keys.mid", [60])
    project.add_track(root, "keys", "midi", "midi/keys.mid")
    saved = versions.save(root, "As it is")["commit"]
    assert versions.restore_scope(root, saved, ["keys"])["undo"] is False
    _notes(root / "midi/keys.mid", [72])
    assert versions.restore_scope(root, saved, ["keys"])["undo"] is True


def restore_over_a_protected_file(root):
    """A restore never swaps away a MIDI file the caller may not write."""
    project.init_song(root, bars=1)
    _notes(root / "midi/keys.mid", [60])
    project.add_track(root, "keys", "midi", "midi/keys.mid")
    saved = versions.save(root, "As it is")["commit"]
    _notes(root / "midi/keys.mid", [72])
    target = (root / "midi/keys.mid").resolve()
    before = target.read_bytes()
    real = os.open

    def denied(path, flags, *args, **kwargs):
        # What Windows does for a write-deny ACL, and POSIX for another user's file.
        if Path(path) == target and flags & os.O_WRONLY:
            raise PermissionError(13, "Permission denied")
        return real(path, flags, *args, **kwargs)

    for mode, opener in ((0o444, real), (0o644, denied)):
        target.chmod(mode)
        os.open = opener
        try:
            versions.restore_scope(root, saved, ["keys"])
        except PermissionError:
            pass
        else:
            raise AssertionError("the protected file was swapped away")
        finally:
            os.open = real
            target.chmod(0o644)
        assert target.read_bytes() == before


def restore_name_case(root):
    """A restored track never takes a name that differs from another track's only in case."""
    project.init_song(root, bars=1)
    _notes(root / "midi/keys.mid", [60, 64, 67, 72])
    project.add_track(root, "Lead", "midi", "midi/keys.mid")
    saved = versions.save_tracks(root, ["Lead"], "Capital")["ref"]
    project.remove_track(root, "Lead")
    _notes(root / "midi/other.mid", [48, 50, 52, 53])
    project.add_track(root, "lead", "midi", "midi/other.mid")
    heard = versions.prepare_pane(root, saved, None, "mix")
    assert {lane["id"] for lane in heard["lanes"]} == {"lead", "Lead-2"} and not heard["partial"], heard
    done = versions.restore_scope(root, saved, ["Lead"])
    assert set(project.load_song(root)["tracks"]) == {"lead", "Lead-2"}, done
    assert done["restored"][0]["track"] == "Lead-2" and any("Lead-2" in w for w in done["warnings"]), done
    daw.render_song(root, encode_flac=False, measure_loudness=False)


def pane_dependencies(root):
    """A pane is rendered again when a file the mix reads outside the sources changes."""
    project.init_song(root, bars=1)
    tone = np.sin(np.arange(96000) * 0.06)
    sf.write(root / "stems/tone.wav", 0.2 * tone, 48000, subtype="FLOAT")
    sf.write(root / "stems/ref.wav", 0.5 * tone, 48000, subtype="FLOAT")
    project.add_track(root, "tone", "stem", "stems/tone.wav")
    song = project.load_song(root)
    song["master"]["reference"] = {"path": "stems/ref.wav", "match": ["rms"], "amount": 1.0}
    project.save_song(root, song)
    first = versions.prepare_pane(root, "current")["audio"]
    assert versions.prepare_pane(root, "current")["audio"] == first
    sf.write(root / "stems/ref.wav", 0.05 * tone, 48000, subtype="FLOAT")
    assert versions.prepare_pane(root, "current")["audio"] != first


def pane_reuse(root):
    """A second Compare pane request reuses the first; a change to our own effects does not."""
    project.init_song(root, bars=1)
    sf.write(root / "stems/tone.wav", 0.2 * np.sin(np.arange(96000) * 0.06), 48000, subtype="FLOAT")
    project.add_track(root, "tone", "stem", "stems/tone.wav")
    song = project.load_song(root)
    song["tracks"]["tone"]["fx"] = [{"fx": "Gain", "gain_db": -3.0}]
    project.save_song(root, song)
    renders, mix, made_by = [], versions._mix, classic_fx.source_hash
    versions._mix = lambda *args: renders.append(1) or mix(*args)
    try:
        first = versions.prepare_pane(root, "current")["audio"]
        assert versions.prepare_pane(root, "current")["audio"] == first and len(renders) == 1, renders
        classic_fx.source_hash = lambda: "other effects"
        versions.prepare_pane(root, "current")
        assert len(renders) == 2, renders
    finally:
        versions._mix, classic_fx.source_hash = mix, made_by


def tempo_key(root):
    """A tempo copy is cached by both tempos: the same mix heard from another tempo is another copy."""
    project.init_song(root, bars=1)
    sf.write(root / "stems/tone.wav", 0.2 * np.sin(np.arange(96000) * 0.06), 48000, subtype="FLOAT")
    project.add_track(root, "tone", "stem", "stems/tone.wav")
    entry = versions.bridge_prepare(root, {"ref": "current"})
    for source in (120, 100, 120):
        made = versions.at_tempo(root, {**entry, "bpm": source}, 80)
        assert abs(made["seconds"] - entry["seconds"] * source / 80) < 1e-3, (source, made["seconds"])


def engine_change(root):
    """A mix cached by one engine is not served by another."""
    project.init_song(root, bars=1)
    sf.write(root / "stems/tone.wav", 0.2 * np.sin(np.arange(96000) * 0.06), 48000, subtype="FLOAT")
    project.add_track(root, "tone", "stem", "stems/tone.wav")
    whole = versions.save(root, "Whole")["commit"]
    part = versions.save_tracks(root, ["tone"], "Part")["ref"]
    renders, mix, hashed = [], versions._mix, daw._engine_source_hash

    def heard():
        for ref in (whole, part):
            entry = versions.prepare_pane(root, ref)
        versions.at_tempo(root, entry, 90)
        return len(renders), len(list((root / ".pawmusic/versions").glob("tempo-*.json")))

    versions._mix = lambda *args: renders.append(1) or mix(*args)
    try:
        first = heard()
        assert heard() == first, "the same engine reuses its copies"
        daw._engine_source_hash = lambda: "another engine"
        assert heard() == (first[0] + 2, first[1] + 1), (first, len(renders))
    finally:
        versions._mix, daw._engine_source_hash = mix, hashed


def bare_restore(root):
    """A whole-song snapshot taken before any comparison still restores a track."""
    project.init_song(root, bars=1)
    _notes(root / "midi/keys.mid", [60, 64, 67, 72])
    project.add_track(root, "keys", "midi", "midi/keys.mid")
    saved = project.snapshot(root, "Keys")
    assert not any((root / ".pawmusic" / name).exists() for name in ("versions", "objects", "compare.json"))
    _notes(root / "midi/keys.mid", [48, 50, 52, 53])
    versions.restore_scope(root, saved, ["keys"])
    assert midi_ops.read_midi(root / "midi/keys.mid").notes[0].pitch == 60


LOCKER = """
import sys
sys.path.insert(0, sys.argv[1])
import project
project.SONG_LOCK_TIMEOUT_S = 0.2
try:
    project.lock_track(sys.argv[2], "keys")
    print("locked")
except project.SongBusyError:
    print("busy")
"""


def restore_lock_race(root):
    """A lock another process saves is never overwritten by a restore that checked before it."""
    project.init_song(root, bars=1)
    _notes(root / "midi/keys.mid", [60, 64, 67, 72])
    project.add_track(root, "keys", "midi", "midi/keys.mid")
    saved = versions.save_tracks(root, ["keys"], "Keys")
    _notes(root / "midi/keys.mid", [48, 50, 52, 53])
    newer = (root / "midi/keys.mid").read_bytes()
    seen, matches = [], versions._matches

    def lock_after_the_check(*args):
        out = subprocess.run([sys.executable, "-B", "-c", LOCKER, str(Path(versions.__file__).parent), str(root)],
                             capture_output=True, text=True, check=True, timeout=60)
        seen.append(out.stdout.strip())
        return matches(*args)

    versions._matches = lock_after_the_check
    try:
        versions.restore_scope(root, saved["ref"], ["keys"])
    finally:
        versions._matches = matches
    if seen == ["locked"]:
        assert (root / "midi/keys.mid").read_bytes() == newer, "restore overwrote a locked track"
        assert project.load_song(root)["tracks"]["keys"].get("locked"), "restore removed the lock"
    else:
        assert seen == ["busy"], seen


def _notes(path, pitches, length=1.0):
    notes = [midi_ops.Note(beat, length, pitch, 96) for beat, pitch in enumerate(pitches)]
    midi_ops.write_midi(midi_ops.MidiDocument(960, 120, (4, 4), notes, []), path)


def _session(root):
    """Everything compare must leave alone: files, branch, index, status and undo history."""
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
             if p.is_file() and p.relative_to(root).parts[0] not in (".git", ".pawmusic", "renders")
             and "blobs" not in p.parts}
    return (files, project._git(root, "ls-files", "--stage").stdout, project._git(root, "rev-parse", "HEAD").stdout,
            project.current_branch(root), project._git(root, "status", "--porcelain").stdout,
            project._git(root, "for-each-ref", "refs/heads").stdout)


def _content(state):
    files = state[0] if isinstance(state, tuple) else _session(state)[0]
    return {k: v for k, v in files.items() if not k.startswith(".paw_cache/")}


def scoped(root):
    project.init_song(root, bars=2)
    _notes(root / "midi/bass.mid", [36, 36, 43, 41, 36, 36, 43, 41])
    _notes(root / "midi/keys.mid", [60, 64, 67, 72, 67, 64, 60, 64], 0.5)
    sf.write(root / "stems/loop.wav", np.sin(np.arange(96000) * 0.05) * np.linspace(0.3, 0, 96000), 48000, subtype="FLOAT")
    project.add_track(root, "bass", "midi", "midi/bass.mid", engine={"type": "synth", "name": "sub_bass"})
    project.add_track(root, "keys", "midi", "midi/keys.mid", sends={"room": -10.0})
    project.add_track(root, "loop", "stem", "stems/loop.wav", gain_db=-6)
    song = project.load_song(root)
    song["master"].update(ceiling_db=None, tail_pad_s=0,
                          sidechain={"key_track": "bass", "targets": {"keys": 0.4}, "attack_ms": 5, "release_ms": 80})
    project.save_song(root, song)
    full_a = versions.save(root, "Song A")
    clean = _session(root)
    bass_a = versions.save_tracks(root, ["bass"], "Round bass")
    assert _session(root) == clean, "a track snapshot changed the open song"
    assert bass_a["line"] == "bass" and bass_a["revision"] == 1 and bass_a["scope"] == "tracks"
    assert "warning" not in bass_a, bass_a
    try:
        versions.require_song_scope(root, bass_a["commit"])
    except ValueError:
        pass
    else:
        raise AssertionError("a track snapshot was accepted for a whole-song branch")
    versions.require_song_scope(root, full_a["commit"])
    branches = project.list_branches(root)
    try:
        project.restore_snapshot(root, bass_a["commit"])
    except Exception:
        pass
    else:
        raise AssertionError("the native restore branched from a track snapshot")
    assert project.list_branches(root) == branches and _session(root) == clean

    _notes(root / "midi/bass.mid", [31, 43, 31, 43, 38, 50, 38, 50], 0.5)
    project.record_state(root, "busier bass")
    bass_b = versions.save_tracks(root, ["bass"], "Octave bass")
    group = versions.save_tracks(root, ["bass", "keys"], "Groove", name="Rhythm")
    assert (bass_b["line"], bass_b["revision"], group["line"], group["revision"]) == ("bass", 2, "rhythm", 1)
    parent = project._git(root, "rev-parse", f"{bass_b['commit']}^").stdout.strip()
    assert parent.startswith(project._git(root, "rev-parse", bass_a["commit"]).stdout.strip()[:7])
    assert project._git(root, "log", "--format=%s", "HEAD").stdout.splitlines()[0] == "Song A"
    listed = versions.list_snapshots(root)["snapshots"]
    lines = {(i["ref"], i.get("line"), i.get("revision"), i["scope"]) for i in listed}
    assert {(bass_a["ref"], "bass", 1, "tracks"), (bass_b["ref"], "bass", 2, "tracks"),
            (group["ref"], "rhythm", 1, "tracks"), (full_a["commit"], None, None, "song")} <= lines, lines
    assert not any(i["ref"] in (bass_a["ref"], group["ref"]) for i in versions.list_versions(root))

    # Unsaved edits on top: a third bass and a quieter loop.
    _notes(root / "midi/bass.mid", [48, 47, 45, 43, 41, 40, 38, 36], 0.25)
    project.update_track(root, "loop", gain_db=-9)
    dirty = _session(root)
    pane = {name: versions.prepare_pane(root, ref, tracks, context) for name, ref, tracks, context in (
        ("a", bass_a["ref"], None, "solo"), ("b", bass_b["ref"], None, "solo"), ("now", "current", ["bass"], "solo"),
        ("a_mix", bass_a["ref"], None, "mix"), ("song_bass", full_a["commit"], ["bass"], "solo"),
        ("group", group["ref"], None, "solo"), ("group_keys", group["ref"], ["keys"], "mix"))}
    assert _session(root) == dirty, "comparison changed the open song"
    audio = {name: entry["audio"] for name, entry in pane.items()}
    assert len({audio["a"], audio["b"], audio["now"], audio["a_mix"]}) == 4, audio
    # A selection renders exactly what the whole-song snapshot holds for that part.
    assert audio["a"] == audio["song_bass"], "track snapshot audio differs from the same part of the song snapshot"
    # Each pane names every track its version holds, also while it plays only some of them.
    full_tracks = list(json.loads(versions._blob(root, full_a["commit"], "song.json"))["tracks"])
    assert "bass" in full_tracks and len(full_tracks) > 1, full_tracks
    assert pane["song_bass"]["available"] == full_tracks == versions.prepare_pane(root, full_a["commit"])["available"]
    assert pane["a"]["available"] == ["bass"] and pane["group"]["available"] == pane["group_keys"]["available"] == group["tracks"]
    assert pane["now"]["available"] == list(project.load_song(root)["tracks"])
    assert [lane["id"] for lane in pane["a"]["lanes"]] == ["bass"] and pane["a"]["scope"]["tracks"] == ["bass"]
    assert [lane["id"] for lane in pane["a_mix"]["lanes"]] == ["bass", "keys", "loop"]
    assert {lane["id"]: lane["match"] for lane in pane["a_mix"]["lanes"]} == {"bass": "same", "keys": "current", "loop": "current"}
    assert all(max(lane["peaks"]) > 0.01 for lane in pane["a_mix"]["lanes"]) and len(pane["a"]["peaks"]) == versions.PEAK_BUCKETS
    assert not any("Ducking" in w for w in pane["group_keys"]["warnings"])
    solo_keys = versions.prepare_pane(root, group["ref"], ["keys"], "solo")
    assert any("Ducking from bass is off" in w for w in solo_keys["warnings"]), solo_keys["warnings"]
    a_wave = sf.read(versions.audio_path(root, audio["a"]))[0]
    b_wave = sf.read(versions.audio_path(root, audio["b"]))[0]
    assert np.abs(a_wave[: len(b_wave)] - b_wave[: len(a_wave)]).max() > 0.05
    # The in-mix pane hears the working loop level, not the snapshot's.
    assert versions.prepare_pane(root, bass_a["ref"], None, "mix")["audio"] == audio["a_mix"]

    # Renamed and removed tracks, and a return the current mix no longer has.
    song = project.load_song(root)
    song["tracks"]["keys2"] = dict(song["tracks"].pop("keys"), id="keys2")
    song["returns"].pop("room")
    song["tracks"]["keys2"]["sends"] = {}
    project.save_song(root, song)
    renamed = versions.prepare_pane(root, group["ref"], None, "mix")
    matches = {lane["id"]: (lane["from"], lane["match"]) for lane in renamed["lanes"]}
    assert matches["keys2"] == ("keys", "renamed") and "keys" not in matches, matches
    assert any("room skipped" in w for w in renamed["warnings"]) and any("now named keys2" in w for w in renamed["warnings"])
    project.undo(root)
    project.remove_track(root, "bass")
    added = versions.prepare_pane(root, bass_b["ref"], None, "mix")
    assert {lane["id"]: lane["match"] for lane in added["lanes"]}["bass"] == "added"
    project.undo(root)

    # Restore one track: unrelated unsaved edits survive, one undo step reverts it.
    project.record_state(root, "unsaved bass and loop")
    before = _session(root)
    keys_edit = project.load_song(root)["tracks"]["loop"]["gain_db"]
    journal = json.loads((root / project.HISTORY_DIR / "journal.json").read_text(encoding="utf-8"))
    restored = versions.restore_scope(root, bass_a["ref"], ["bass"])
    assert restored["restored"] == [{"track": "bass", "from": "bass", "match": "same", "source": "midi/bass.mid"}]
    assert (root / "midi/bass.mid").read_bytes() == versions._blob(root, bass_a["commit"], "midi/bass.mid")
    song = project.load_song(root)
    assert song["tracks"]["loop"]["gain_db"] == keys_edit and set(song["tracks"]) == {"bass", "keys", "loop"}
    assert project._git(root, "rev-parse", "HEAD").stdout == before[2] and project.current_branch(root) == before[3]
    assert versions.prepare_pane(root, "current", ["bass"], "solo")["audio"] == audio["a"]
    after = json.loads((root / project.HISTORY_DIR / "journal.json").read_text(encoding="utf-8"))
    assert after["index"] == journal["index"] + 1 == len(after["states"]) - 1
    assert after["states"][-1]["label"] == "Restore bass from bass r1"
    project.undo(root)
    assert _content(root) == _content(before), "undo did not return the exact pre-restore song"
    # A stem restore never writes over the recording: it comes back as a new file, and undo points back.
    loop_now = (root / "stems/loop.wav").read_bytes()
    sf.write(root / "stems/loop.wav", np.zeros((4800, 1)), 48000, subtype="FLOAT")
    project.record_state(root, "silence loop")
    silent = (root / "stems/loop.wav").read_bytes()
    versions.restore_scope(root, full_a["commit"], ["loop"])
    heard = lambda: (root / project.load_song(root)["tracks"]["loop"]["source"]).read_bytes()
    assert heard() == loop_now and project.load_song(root)["tracks"]["loop"]["gain_db"] == -6
    assert (root / "stems/loop.wav").read_bytes() == silent
    project.undo(root)
    assert heard() == silent and project.load_song(root)["tracks"]["loop"]["source"] == "stems/loop.wav"
    project.redo(root)
    assert heard() == loop_now and (root / "stems/loop.wav").read_bytes() == silent
    # Locks and bad input fail before anything is written.
    project.lock_track(root, "keys")
    guarded = _session(root)
    for args, error in (((group["ref"], ["keys"]), PermissionError), ((bass_a["ref"], ["keys"]), ValueError),
                        (("zzzz", ["bass"]), ValueError), ((bass_a["ref"], []), ValueError)):
        try:
            versions.restore_scope(root, *args)
        except error:
            continue
        raise AssertionError(f"restore accepted {args}")
    now = _session(root)
    assert now == guarded, ([k for k in set(now[0]) | set(guarded[0]) if now[0].get(k) != guarded[0].get(k)], [a == b for a, b in zip(now, guarded)])
    for bad in (lambda: versions.save_tracks(root, ["nope"], "x"), lambda: versions.save_tracks(root, ["bass"], ""),
                lambda: versions.prepare_pane(root, bass_a["ref"], ["keys"]), lambda: versions.prepare_pane(root, "current", None, "side")):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("invalid scope accepted")
    # A locked track snapshots with its lock and restores verified.
    locked = versions.save_tracks(root, ["keys"], "Locked keys")
    assert json.loads(project._git(root, "show", f"{locked['commit']}:{versions.TRACK_SONG}").stdout)["tracks"]["keys"]["locked"]
    state = versions.comparison_state(root, {"action": "assign", "slot": "B", "ref": bass_b["ref"], "context": "mix"})
    state = versions.comparison_state(root, {"action": "pin", "ref": group["ref"]})
    assert state["panes"]["B"] == {"ref": bass_b["ref"], "tracks": None, "context": "mix"} and group["ref"] in state["pins"]
    assert _session(root)[0] == guarded[0]


def tempo(root):
    """Heard together in bar-and-beat mode, a column at another tempo is a pitch-kept copy; the song never changes."""
    project.init_song(root, bars=2)
    rate = 48000
    tone = 0.4 * np.sin(2 * np.pi * 440 * np.arange(4 * rate) / rate)
    click = int(0.006 * rate)
    for k in range(8):
        tone[k * rate // 2: k * rate // 2 + click] += 0.3 * np.hanning(click) * np.sin(2 * np.pi * 4000 * np.arange(click) / rate)
    sf.write(root / "stems/tone.wav", np.stack([tone, 0.5 * tone], axis=1), rate, subtype="FLOAT")
    project.add_track(root, "tone", "stem", "stems/tone.wav")
    versions.save(root, "Tone")
    clean = _session(root)
    entry = versions.bridge_prepare(root, {"ref": "current"})
    slower = versions.bridge_prepare(root, {"ref": "current", "bpm": 96})
    assert slower["bpm"] == 96 and slower["sourceBpm"] == entry["bpm"] == 120 and slower["audio"] != entry["audio"]
    assert abs(slower["seconds"] - entry["seconds"] * 120 / 96) < 1e-3, (slower["seconds"], entry["seconds"])
    assert versions.bridge_prepare(root, {"ref": "current", "bpm": 96})["audio"] == slower["audio"], "the copy is cached"
    assert versions.bridge_prepare(root, {"ref": "current", "bpm": 120})["audio"] == entry["audio"]

    def pitch(digest):
        audio, sr = sf.read(versions.audio_path(root, digest), always_2d=True)
        body = audio[sr // 2: sr // 2 + sr, 0]
        spectrum = np.abs(np.fft.rfft(body * np.hanning(len(body))))
        return np.argmax(spectrum) * sr / len(body), audio
    before, original = pitch(entry["audio"])
    after, stretched = pitch(slower["audio"])
    assert abs(before - 440) < 2 and abs(after - before) < 2, (before, after)
    balance = [float(np.sqrt(np.mean(a[rate:2 * rate, 1] ** 2) / np.mean(a[rate:2 * rate, 0] ** 2))) for a in (original, stretched)]
    assert stretched.shape[1] == 2 and abs(balance[1] - balance[0]) < 0.02 and balance[0] < 0.9, balance
    def beats(audio):
        sos = signal.butter(4, [3400, 4600], "bandpass", fs=rate, output="sos")
        level = np.abs(signal.hilbert(signal.sosfiltfilt(sos, audio[:, 0])))
        return signal.find_peaks(level, height=level.max() * 0.4, distance=rate // 5)[0] / rate
    heard = beats(stretched)[1:7]
    grid = beats(original)[1:7] * 120 / 96
    assert np.abs(heard - grid).max() < 0.001, (heard - grid) * 1000
    for bad in (0, 1000, "96", True, float("nan")):
        try:
            versions.bridge_prepare(root, {"ref": "current", "bpm": bad})
        except ValueError:
            continue
        raise AssertionError(f"bpm {bad!r} accepted")
    state = versions.comparison_state(root, {"action": "settings", "listen": "together", "muted": ["C", "A"]})
    assert state["listen"] == "together" and state["muted"] == ["A", "C"]
    for bad in ({"listen": "all"}, {"muted": ["D"]}, {"muted": "A"}, {"muted": ["A", "A"]}):
        try:
            versions.comparison_state(root, {"action": "settings", **bad})
        except ValueError:
            continue
        raise AssertionError(f"settings {bad} accepted")
    assert versions.comparison_state(root)["listen"] == "together"
    try:
        versions.comparison_state(root, {"action": "settings", "replay": True})
    except ValueError as exc:
        assert "one version at a time" in str(exc), exc
    else:
        raise AssertionError("replay accepted while listening together")
    state = versions.comparison_state(root, {"action": "settings", "listen": "switch", "replay": True, "passage": [4, 5]})
    assert (state["listen"], state["replay"], state["passage"]) == ("switch", True, [4, 5])
    state = versions.comparison_state(root, {"action": "settings", "passage": [4.5, 6.25]})
    assert state["replay"] is True and state["passage"] == [4.5, 6.25]
    state = versions.comparison_state(root, {"action": "settings", "listen": "together"})
    assert state["replay"] is False and state["passage"] == [4.5, 6.25], "Together turns replay off and keeps the passage"
    for bad in ({"replay": "yes"}, {"replay": 1}, {"passage": [5, 4]}, {"passage": [4, 4]}, {"passage": [0.5, 2]},
                {"passage": [4]}, {"passage": [4, float("nan")]}, {"passage": [True, 3]}, {"passage": "4-5"}):
        try:
            versions.comparison_state(root, {"action": "settings", "listen": "switch", **bad})
        except ValueError:
            continue
        raise AssertionError(f"settings {bad} accepted")
    assert versions.comparison_state(root)["passage"] == [4.5, 6.25]
    assert _session(root) == clean, "tempo matching changed the song"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp) / "demo")
        missing(Path(tmp) / "missing")
        bundles(Path(tmp) / "bundles")
        restore_routing(Path(tmp) / "routing")
        restore_automated_routing(Path(tmp) / "automated-routing")
        scoped(Path(tmp) / "scoped")
        tempo(Path(tmp) / "tempo")
        tempo_key(Path(tmp) / "tempo-key")
        snapshot_checkout(Path(tmp) / "snapshot-checkout")
        pane_dependencies(Path(tmp) / "pane-dependencies")
        pane_reuse(Path(tmp) / "pane-reuse")
        restore_unjournaled_source(Path(tmp) / "restore-json")
        restore_name_case(Path(tmp) / "restore-case")
        restore_of_what_is_there(Path(tmp) / "restore-noop")
        restore_over_a_protected_file(Path(tmp) / "restore-protected")
        restore_undone_then_switch(Path(tmp) / "restore-switch")
        restore_twice(Path(tmp) / "restore-twice")
        rewritten_midi_comes_back(Path(tmp) / "rewritten-midi")
        relocated_siblings(Path(tmp) / "siblings")
        numbered_beside_a_snapshot_name(Path(tmp) / "numbered")
        pane_over_a_lost_recording(Path(tmp) / "pane-lost")
        pane_of_a_selection(Path(tmp) / "pane-selection")
        restore_keeps_a_newer_recording(Path(tmp) / "restore-newer")
        snapshot_during_restore(Path(tmp) / "snapshot-during-restore")
        restore_beside_a_sibling(Path(tmp) / "restore-sibling")
        restore_keeps_lock_checks_inside(Path(tmp) / "restore-lock-path")
        panes_keep_the_song(Path(tmp) / "panes")
        restore_names_apart_in_any_case(Path(tmp) / "restore-any-case")
        pane_outside_file(Path(tmp) / "pane-outside")
        snapshot_listing(Path(tmp) / "listing")
        restore_shared_source(Path(tmp) / "restore-shared")
        restore_missing_source(Path(tmp) / "restore-missing")
        engine_change(Path(tmp) / "engine-change")
        bare_restore(Path(tmp) / "bare-restore")
        restore_lock_race(Path(tmp) / "lock-race")
    print("PASS versions")
