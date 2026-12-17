"""Non-destructive, content-addressed playback for Git-backed songs."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

import project


def missing_instruments(song: dict) -> list[dict]:
    """Suggest alternatives without altering any MIDI, locks or engine choices."""
    missing = []
    for tid, track in song["tracks"].items():
        spec = track.get("engine") or {}
        kind = spec.get("type")
        if kind not in {"paw", "vst3", "sfz"} or track.get("kind") != "midi":
            continue
        name = spec.get("name") or Path(spec.get("path") or "").stem or kind
        try:
            if kind == "paw":
                import perform
                available = perform.where(name).is_file()
                if spec.get("preset"):
                    perform.preset("instruments", spec["preset"])
            else:
                available = Path(spec.get("path") or "").is_file()
        except (OSError, ValueError, KeyError):
            available = False
        if available:
            continue
        hints = (tid + " " + name).lower()
        suggestion = next((synth for pattern, synth in (
            ("drum|percussion|kick|snare|kit", "kit"), ("bass|sub", "sub_bass"),
            ("string|pad|choir|organ", "pad"), ("lead|brass", "saw"), ("flute|wind", "sine"),
        ) if re.search(pattern, hints)), "pluck")
        missing.append({"track": tid, "name": name, "locked": bool(track.get("locked")),
                        "suggested": {"type": "synth", "name": suggestion}})
    return missing


def audio_path(root: Path, digest: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Invalid version audio id")
    path = project.resolve_song_asset(root, f".pawmusic/objects/{digest}.wav")
    if not path.is_file():
        raise FileNotFoundError("Version mix unavailable. Prepare the version again.")
    return path


def list_versions(root: Path) -> list[dict]:
    project.require_song_repo(root)
    log = project._git(root, "log", "--branches", "HEAD", "--date-order",
                       "--format=%h%x09%s").stdout
    return [{"ref": short, "commit": short, "subject": subject}
            for short, subject in (line.split("\t", 1) for line in log.splitlines())]


def _working_copy(root: Path, dest: Path):
    original = (root / "song.json").read_bytes()
    song = json.loads(original)
    sources = {track["source"] for track in song["tracks"].values()}
    reference = (song.get("master", {}).get("reference") or {}).get("path")
    if reference and (not Path(reference).is_absolute() or Path(reference).resolve().is_relative_to(root)):
        sources.add(reference)
    for name in sources:
        source = project.resolve_song_asset(root, name)
        target = project.resolve_song_asset(dest, source.relative_to(root).as_posix())
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if project.file_sha256(source) != project.file_sha256(target):
            raise RuntimeError("The source changed while preparing playback. Retry comparison.")
    if (root / "song.json").read_bytes() != original:
        raise RuntimeError("The song changed while preparing playback. Retry comparison.")
    (dest / "song.json").write_bytes(original)


def _unpack(root: Path, dest: Path, revision: str):
    archive = dest.parent / "version.tar"
    project._git(root, "archive", "--format=tar", f"--output={archive}", revision)
    with tarfile.open(archive, "r:") as tar:
        for member in tar:
            if not (member.isdir() or member.isfile()):
                raise ValueError("A version cannot contain links or special files.")
            tar.extract(member, dest, filter="data")
    archive.unlink()


def _rebase_legacy_paths(root: Path, dest: Path, song: dict) -> None:
    # Validate locks against the archived bytes and original metadata before
    # changing any legacy absolute paths in this disposable copy.
    changed = False
    for tid, track in song["tracks"].items():
        if not Path(track["source"]).is_absolute():
            continue
        rel = project.resolve_song_asset(root, track["source"]).relative_to(root).as_posix()
        if track.get("locked") and project.compute_track_lock_sha256(dest, track, source=rel) != track.get("lock_sha256"):
            raise ValueError(f"Locked track integrity check failed for {tid}")
        track["source"] = rel
        if track.get("locked"):
            track["lock_sha256"] = project.compute_track_lock_sha256(dest, track)
        changed = True
    ref = song.get("master", {}).get("reference") or {}
    if ref.get("path") and Path(ref["path"]).is_absolute():
        path = Path(ref["path"]).resolve()
        if path.is_relative_to(root):
            ref["path"] = path.relative_to(root).as_posix()
            changed = True
    if changed:
        project._write_json(dest / "song.json", song)


def _mix(root: Path, dest: Path) -> dict:
    import daw

    song = project.load_song(dest)
    _rebase_legacy_paths(root, dest, song)
    receipt = daw.render_song(dest, tag="version", encode_flac=False,
                              vst_host_mode=os.environ.get("PAWMUSIC_VST_HOST", "process"))
    mix = Path(receipt["master_wav"])
    digest = project.file_sha256(mix)
    target = project.resolve_song_asset(root, f".pawmusic/objects/{digest}.wav")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or project.file_sha256(target) != digest:
        os.replace(mix, target)
    lufs = (receipt.get("loudness") or {}).get("lufs")
    loop = song.get("loop") or {}
    if receipt["seconds"] < 0.4 or (lufs is not None and lufs <= -70):
        lufs = None
    return {"audio": digest, "bpm": song["bpm"], "meter": song.get("time_signature", [4, 4]),
            "partial": bool(receipt.get("partial")), "failed": list(receipt.get("track_errors") or {}),
            "startBar": loop.get("start_bar", 0) if loop.get("enabled") else 0,
            "seconds": receipt["seconds"], "lufs": lufs if lufs is not None and math.isfinite(lufs) else None}


def prepare(root: Path, ref: str) -> dict:
    root = Path(root).resolve()
    store = project.resolve_song_asset(root, ".pawmusic/versions")
    store.mkdir(parents=True, exist_ok=True)
    if ref != "current":
        if not re.fullmatch("[0-9a-f]{4,64}", ref):
            raise ValueError("Expected a version commit or current")
        project.require_song_repo(root)
        revision = project._git(root, "rev-parse", "--verify", ref + "^{commit}").stdout.strip()
        record = store / f"{revision}.json"
        if record.is_file():
            try:
                entry = json.loads(record.read_text(encoding="utf-8"))
                intact = project.file_sha256(audio_path(root, entry["audio"])) == entry["audio"]
            except (KeyError, TypeError, ValueError, FileNotFoundError):
                intact = False
            if intact:
                return entry
    with tempfile.TemporaryDirectory(dir=store) as tmp:
        dest = Path(tmp) / "song"
        for path in ("midi", "stems", "takes", "renders"):
            (dest / path).mkdir(parents=True, exist_ok=True)
        if ref == "current":
            _working_copy(root, dest)
            return _mix(root, dest)
        _unpack(root, dest, revision)
        entry = _mix(root, dest)
        if not entry["partial"]:
            project._write_json(record, entry)
        return entry


def comparison_state(root: Path, change: dict | None = None) -> dict:
    """Keep the same pins across dashboards, CLI calls and connector sessions."""
    path = project.resolve_song_asset(root, ".pawmusic/compare.json")
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
    else:
        original = (project.load_song(root).get("recovery") or {}).get("original")
        state = {"pins": [original] if original else [], "mode": "beats", "matched": True,
                 "ref": "current", "seconds": 0}
    if not change or change.get("action") in ("open", "status", "close"):
        return state
    action = change.get("action")
    if action in ("pin", "unpin", "switch"):
        ref = change.get("ref")
        if action == "unpin":
            state["pins"] = [p for p in state["pins"] if p != ref]
            if state["ref"] == ref:
                state["ref"] = "current"
        elif ref != "current":
            if ref not in {item["ref"] for item in list_versions(root)}:
                raise ValueError("Unknown version")
            if ref not in state["pins"]:
                state["pins"].append(ref)
        if action == "switch":
            state["ref"] = ref
    if "matched" in change:
        if type(change["matched"]) is not bool:
            raise ValueError("matched must be true or false")
        state["matched"] = change["matched"]
    if "mode" in change:
        if change["mode"] not in ("beats", "seconds"):
            raise ValueError("Choose beats or seconds")
        state["mode"] = change["mode"]
    if "seconds" in change:
        value = change["seconds"]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid playback position")
        state["seconds"] = value
    project._write_json(path, state)
    return state


def save(root: Path, message: str) -> dict:
    commit = project.snapshot(root, message)
    saved = {"commit": commit, "message": message, "branch": project.current_branch(root)}
    try:
        saved.update(prepare(root, commit))
        comparison_state(root, {"action": "pin", "ref": commit})
        if saved.get("partial"):
            saved["warning"] = "Editable version saved. Partial preview only. Missing " + ", ".join(saved["failed"])
    except Exception as exc:
        # Never suggest retrying the Git write once it has succeeded.
        saved["warning"] = f"Saved editable version {commit}. Mix unavailable until repaired: {exc}"
    return saved
