"""Synthetic version and history regression checks. Never opens a real song."""
from pathlib import Path
import tempfile
import sys
import json

import soundfile as sf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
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
        def upload_file(self, path):
            return {"upload_id": "stub"}

        def run_job(self, **kw):
            return {"artifacts": [{"artifact_id": "test"}], "engine": "stub",
                    "license": "stub", "commercial_ok": True, "job_id": "test"}

        def download_artifact(self, key, path):
            sf.write(path, samples * .5, 48000, subtype="FLOAT")
            return {"sha256": project.file_sha256(path)}

    old = source.read_bytes()
    remote.remote_repaint(Worker(), root, "test", 0, 1, "quieter")
    new = source.read_bytes()
    assert new != old
    project.undo(root)
    assert source.read_bytes() == old
    project.redo(root)
    assert source.read_bytes() == new
    assert project.verify_locks(root) == []
    generated = remote.remote_generate(Worker(), root, "test", "new take", duration=1)
    take = root / generated["track"]["source"]
    assert take != source and take.exists() and source.read_bytes() == new
    project.undo(root)
    assert project.load_song(root)["tracks"]["test"]["source"] == "stems/test.wav"
    assert source.read_bytes() == new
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
    assert sf.info(versions.audio_path(root, a["audio"])).frames == 96000
    legacy = project.load_song(root)
    legacy["tracks"]["test"]["source"] = str(source)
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
    project.add_track(root, "bass", "midi", "midi/bass.mid",
                      engine={"type": "vst3", "path": str(root / "absent.vst3")})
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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp) / "demo")
        missing(Path(tmp) / "missing")
    print("PASS versions")
