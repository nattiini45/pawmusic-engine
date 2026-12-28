"""Non-destructive, content-addressed playback for Git-backed songs.

Whole-song snapshots are commits on the song's branches. Track snapshots are
commits under refs/pawmusic/snapshots/<line>: a reduced song (tracks.json) with the
selected tracks, their sources and a scope manifest. They are written with
plumbing into a private index, so HEAD, the index, the working tree and the
undo journal never change. Each save of a line appends one revision.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import tarfile
import tempfile

import project
import plugin_paths
import recordings
from child_process import run_child

SNAPSHOT_REFS = "refs/pawmusic/snapshots/"
MANIFEST = "snapshot.json"
# Track snapshots keep their reduced song under another name, so nothing that expects a
# whole song at song.json (such as branching with project.restore_snapshot) accepts one.
TRACK_SONG = "tracks.json"
MANIFEST_FORMAT = "pawmusic-scope/1"
PEAK_BUCKETS = 600
CONTEXTS = ("solo", "mix")
LISTEN = ("switch", "together")
_NO_COMMIT = "0" * 40
_GENERATED = (".git", ".pawmusic", ".paw_cache", "renders")


def _plugin_available(path, kind: str) -> bool:
    # Availability is whatever the trust check accepts. A host that validates
    # VST3 bundle folders is asked to, so a valid bundle is never reported missing.
    trusted = plugin_paths.trusted_file
    if kind == "vst3" and "bundle" in inspect.signature(trusted).parameters:
        return trusted(path, kind, bundle=True).exists()
    return trusted(path, kind).exists()


def missing_instruments(song: dict) -> list[dict]:
    """Suggest alternatives without altering any MIDI, locks or engine choices."""
    missing = []
    for tid, track in song["tracks"].items():
        spec = track.get("engine") or {}
        kind = spec.get("type")
        if kind not in {"paw", "vst3", "sfz", "strings"} or track.get("kind") != "midi":
            continue
        name = spec.get("name") or Path(spec.get("path") or "").stem or kind
        try:
            if kind == "paw":
                import perform
                available = plugin_paths.rack_file(name, project.sound_of(song, spec)).is_file()
                if spec.get("preset"):
                    perform.preset("instruments", spec["preset"])
            elif kind == "strings":
                import string_parts
                string_parts.resolve(spec)
                available = True
            else:
                available = _plugin_available(spec.get("path"), kind)
        except (OSError, ValueError, KeyError) as error:
            # A rebuild that setup has not added yet is not a missing instrument: the render says what to do.
            available = type(error).__name__ == "SetupNeeded"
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


def _recordings(track: dict) -> tuple[str, ...]:
    """The files a track plays: its own and any its clips name."""
    return (track["source"], *project.own_sources(track))


def _moved_clips(track: dict, moved: dict[str, str]) -> None:
    """Point the clips that name a recording at where it lies now, leaving the song read from untouched."""
    if moved:
        track["clips"] = [dict(clip, source=moved.get(clip["source"], clip["source"])) if clip.get("source") else clip
                          for clip in track["clips"]]


def _working_copy(root: Path, dest: Path, heard: list[str] | None = None):
    """Copy the song and what it reads. With ``heard``, a file only other tracks name may be missing."""
    original = (root / "song.json").read_bytes()
    song = json.loads(original)
    sources = {name for track in song["tracks"].values() for name in _recordings(track)}
    spare = set()
    if heard is not None:
        spare = sources - {name for tid, track in song["tracks"].items() if tid in heard for name in _recordings(track)}
    reference = (song.get("master", {}).get("reference") or {}).get("path")
    if reference and (not Path(reference).is_absolute() or Path(reference).resolve().is_relative_to(root)):
        sources.add(reference)
    # A missing patch file fails the channel that needs it when it prints, not the whole copy.
    sources.update(name for name in plugin_paths.patch_names(song) if (root / name).is_file())
    for name in sources:
        source = project.resolve_song_asset(root, name)
        if name in spare and not source.is_file():
            continue
        rel = source.relative_to(root).as_posix()
        if recordings.owns(rel):
            recordings.place(root, dest, {rel: None})  # never written, so it needs no second copy
            continue
        target = project.resolve_song_asset(dest, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if project.file_sha256(source) != project.file_sha256(target):
            raise RuntimeError("The source changed while preparing playback. Retry comparison.")
    if (root / "song.json").read_bytes() != original:
        raise RuntimeError("The song changed while preparing playback. Retry comparison.")
    (dest / "song.json").write_bytes(original)


def _unpack(root: Path, dest: Path, revision: str, heard: list[str] | None = None):
    """With ``heard``, a recording only other tracks play is left out, so it may be missing."""
    archive = dest.parent / "version.tar"
    project._git(root, "archive", "--format=tar", f"--output={archive}", revision)
    with tarfile.open(archive, "r:") as tar:
        for member in tar:
            if not (member.isdir() or member.isfile()):
                raise ValueError("A version cannot contain links or special files.")
            tar.extract(member, dest, filter="data")
    archive.unlink()
    recordings.place(root, dest, _recordings_of(root, dest, heard))


def _recordings_of(root: Path, dest: Path, heard: list[str] | None = None) -> dict[str, str | None]:
    """The recordings an unpacked version needs from the song folder, with the hash each had when saved."""
    def read(name: str) -> dict:
        path = dest / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    song = read(TRACK_SONG) or read("song.json")
    wanted = {rel: None for rel in recordings.named(root.resolve(), song) if not (dest / rel).is_file()}
    listed = {rel: entry["sha256"] for rel, entry in read(recordings.LIST).items()}
    for row in (read(MANIFEST).get("sources") or {}).values():
        listed.update({row["path"]: row["sha256"], **(row.get("clips") or {})})
    wanted.update((rel, sha) for rel, sha in listed.items() if recordings.owns(rel) and not (dest / rel).is_file())
    if heard is not None:
        def played(mine: bool) -> set[str]:
            tracks = {tid: t for tid, t in (song.get("tracks") or {}).items() if (tid in heard) == mine}
            return set(recordings.named(root.resolve(), {"tracks": tracks}))

        for rel in played(False) - played(True):
            wanted.pop(rel, None)
    return wanted


def _rebase_legacy_paths(root: Path, dest: Path, song: dict) -> None:
    # Validate locks against the archived bytes and original metadata before
    # changing any legacy absolute paths in this disposable copy.
    changed = False
    for tid, track in song["tracks"].items():
        if not Path(track["source"]).is_absolute():
            continue
        rel = project.resolve_song_asset(root, track["source"]).relative_to(root).as_posix()
        if not (dest / rel).is_file():
            continue  # only a track the preview replaces may be missing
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
    rendered = receipt.get("track_stats") or {}
    lanes = []
    for tid, track in song["tracks"].items():
        stem = mix.parent / "stems" / f"{tid}.wav"
        lanes.append({"id": tid, "kind": track.get("kind"), "muted": bool(track.get("mute")),
                      "peaks": _peaks(stem) if tid in rendered and stem.is_file() else []})
    peaks = _peaks(mix)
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
            "seconds": receipt["seconds"], "lufs": lufs if lufs is not None and math.isfinite(lufs) else None,
            "peaks": peaks, "lanes": lanes}


def _peaks(path: Path) -> list[float]:
    """Peak level per bucket across the whole file, for drawing a true waveform."""
    import numpy as np
    import soundfile as sf

    audio, _ = sf.read(str(path), always_2d=True, dtype="float32")
    level = np.max(np.abs(audio), axis=1) if audio.size else np.zeros(0, dtype=np.float32)
    if not len(level):
        return []
    edges = np.linspace(0, len(level), min(PEAK_BUCKETS, len(level)) + 1).astype(int)[:-1]
    return [round(float(value), 3) for value in np.maximum.reduceat(level, edges)]


def _engine() -> str:
    import daw

    made_by = "\0".join((daw._engine_source_hash(), daw.np.__version__, daw.scipy.__version__))
    return hashlib.sha256(made_by.encode("utf-8")).hexdigest()[:16]


def prepare(root: Path, ref: str) -> dict:
    root = Path(root).resolve()
    store = project.resolve_song_asset(root, ".pawmusic/versions")
    store.mkdir(parents=True, exist_ok=True)
    if ref != "current":
        if not re.fullmatch("[0-9a-f]{4,64}", ref):
            raise ValueError("Expected a version commit or current")
        project.require_song_repo(root)
        revision = project._git(root, "rev-parse", "--verify", ref + "^{commit}").stdout.strip()
        # The marker keeps a mix printed by an engine without the in-tune loop from being reused.
        saved = _blob(root, revision, "song.json")
        stored = json.loads(saved)
        marker = "-tuned-pluck" if any(map(project.is_tuned_pluck, stored["tracks"].values())) else ""
        if b'"paw:' in saved:
            import daw

            marker += "-core" + daw._core_host().core_sha256()[:12]
        # A file the mix reads outside the song is part of the key, as it is for the panes.
        external = _external(root, stored)
        if external is not None:
            marker += "-" + hashlib.sha256(json.dumps(external, default=str).encode()).hexdigest()[:16]
        record = store / f"{revision}{marker}-{_engine()}.json"
        if external is not None and record.is_file():
            try:
                entry = json.loads(record.read_text(encoding="utf-8"))
                intact = (project.file_sha256(audio_path(root, entry["audio"])) == entry["audio"]
                          and "lanes" in entry)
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
        if not entry["partial"] and external is not None:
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
            if ref not in {item["ref"] for item in list_snapshots(root)["snapshots"]}:
                raise ValueError("Unknown version")
            if ref not in state["pins"]:
                state["pins"].append(ref)
        if action == "switch":
            state["ref"] = ref
            if change.get("slot") is not None:
                state["slot"] = _slot(change["slot"])
    elif action == "assign":
        slot = _slot(change.get("slot"))
        panes = dict(state.get("panes") or {})
        if change.get("ref") is None:
            panes.pop(slot, None)
        else:
            ref = change["ref"]
            if ref != "current" and ref not in {item["ref"] for item in list_snapshots(root)["snapshots"]}:
                raise ValueError("Unknown version")
            context = change.get("context", "solo")
            if context not in CONTEXTS:
                raise ValueError("Choose solo or mix")
            panes[slot] = {"ref": ref, "tracks": _track_ids(change.get("tracks"), required=False), "context": context}
        state["panes"] = panes
    if "matched" in change:
        if type(change["matched"]) is not bool:
            raise ValueError("matched must be true or false")
        state["matched"] = change["matched"]
    if "mode" in change:
        if change["mode"] not in ("beats", "seconds"):
            raise ValueError("Choose beats or seconds")
        state["mode"] = change["mode"]
    if "listen" in change:
        if change["listen"] not in LISTEN:
            raise ValueError("Choose switch or together")
        state["listen"] = change["listen"]
    if "muted" in change:
        muted = change["muted"]
        if not isinstance(muted, list) or len(set(muted)) != len(muted):
            raise ValueError("muted must list panes A, B or C once each")
        state["muted"] = sorted(_slot(slot) for slot in muted)
    if "replay" in change:
        if type(change["replay"]) is not bool:
            raise ValueError("replay must be true or false")
        state["replay"] = change["replay"]
    if "passage" in change:
        passage = change["passage"]
        if (not isinstance(passage, list) or len(passage) != 2
                or any(type(bar) not in (int, float) or not math.isfinite(bar) for bar in passage)
                or passage[0] < 1 or passage[1] <= passage[0]):
            raise ValueError("passage is [first bar, end bar], counted from bar 1, ending after it starts")
        state["passage"] = list(passage)
    # Replay plays one version at a time: choosing Together turns it off.
    if state.get("listen") == "together" and state.get("replay"):
        if change.get("replay") is True:
            raise ValueError("Replay plays one version at a time; choose listen switch")
        state["replay"] = False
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


# ---- scoped snapshots ------------------------------------------------------


def _slot(value) -> str:
    if value not in ("A", "B", "C"):
        raise ValueError("Choose pane A, B or C")
    return value


def _track_ids(value, required: bool = True) -> list[str] | None:
    if value is None and not required:
        return None
    if not isinstance(value, list) or not value or len(value) > 64:
        raise ValueError("Choose between 1 and 64 tracks")
    if any(type(item) is not str or not item for item in value) or len(set(value)) != len(value):
        raise ValueError("Tracks must be distinct track names")
    return list(value)


def _git_bytes(root: Path, *args: str, data: bytes | None = None, index: Path | None = None,
               check: bool = True) -> sp.CompletedProcess[bytes]:
    env = project._git_env()
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    options = {"input": data} if data is not None else {"stdin": sp.DEVNULL}
    project.check_song_git(root)
    try:
        cp = run_child(["git", "-C", str(root), *project.GIT_OPTIONS, *args], capture_output=True,
                       env=env, timeout=project.GIT_TIMEOUT_S, **options)
    except sp.TimeoutExpired:
        raise RuntimeError(f"git {args[0]} timed out") from None
    if check and cp.returncode:
        raise RuntimeError(f"git {args[0]} failed: {cp.stderr.decode('utf-8', 'replace').strip()}")
    return cp


def _resolve(root: Path, ref: str) -> str:
    if not re.fullmatch("[0-9a-f]{4,64}", ref or ""):
        raise ValueError("Expected a snapshot commit")
    project.require_song_repo(root)
    return project._git(root, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").stdout.strip()


def _manifest(root: Path, revision: str) -> dict | None:
    cp = _git_bytes(root, "cat-file", "blob", f"{revision}:{MANIFEST}", check=False)
    if cp.returncode:
        return None
    try:
        data = json.loads(cp.stdout)
    except ValueError:
        return None
    return data if isinstance(data, dict) and data.get("format") == MANIFEST_FORMAT else None


def require_song_scope(root: Path, ref: str) -> None:
    """Branching checks out the whole tree, so it only accepts whole-song snapshots."""
    if re.fullmatch("[0-9a-f]{4,64}", ref or "") and _manifest(Path(root), _resolve(Path(root), ref)):
        raise ValueError("This is a track snapshot. Restore its tracks instead of branching.")


def _identity(track: dict) -> str | None:
    """A rename keeps provenance. Two tracks with the same origin and creation time are one track."""
    origin = track.get("provenance") or {}
    if not origin.get("created_at"):
        return None
    return json.dumps([origin.get("origin"), origin.get("created_at")])


def _dependencies(track: dict, song: dict) -> str | None:
    """Fingerprint installed instruments and effects. These live outside the song."""
    try:
        import daw
        deps = daw._raw_dependencies(track, song)
    except Exception:
        return None
    return hashlib.sha256(json.dumps(deps, sort_keys=True, default=str).encode()).hexdigest()


def _line(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48].strip("-")
    return slug or "tracks"


@project._song_write
def _read_scope(root: Path, tracks: list[str]) -> tuple[dict, dict[str, bytes], set[str]]:
    """Read the selected tracks with their source bytes as one consistent state, and name those
    that share their origin, kind and source with another track of the song.

    Under the song lock, so an edit that writes a source and then the song is never seen halfway.
    """
    raw = project.song_json_path(root).read_bytes()
    song = json.loads(raw)
    unknown = [tid for tid in tracks if tid not in song["tracks"]]
    if unknown:
        raise ValueError("Unknown track: " + ", ".join(unknown))
    files: dict[str, bytes | None] = {}
    in_git = project._recordings_in_git(root)
    scope = {}
    for tid in tracks:
        track = dict(song["tracks"][tid])
        source = project.resolve_song_asset(root, track["source"])
        rel = source.relative_to(root.resolve()).as_posix()
        if rel.split("/")[0] in _GENERATED or rel in ("song.json", MANIFEST, TRACK_SONG):
            raise ValueError(f"Copy generated audio to a source folder before snapshotting {tid}")
        if not source.is_file():
            raise FileNotFoundError(f"Track {tid} has no source file")
        if track.get("locked") and project.compute_track_lock_sha256(root, track) != track.get("lock_sha256"):
            raise ValueError(f"Locked track integrity check failed for {tid}")
        if rel != track["source"]:
            track["source"] = rel
            if track.get("locked"):
                track["lock_sha256"] = project.compute_track_lock_sha256(root, track)
        # A recording kept outside Git is named by hash in the snapshot, not stored in it.
        files[rel] = None if recordings.owns(rel) and rel not in in_git else source.read_bytes()
        moved = {}
        for name in project.own_sources(track):
            own = project.resolve_song_asset(root, name)
            there = own.relative_to(root.resolve()).as_posix()
            if there.split("/")[0] in _GENERATED or there in ("song.json", MANIFEST, TRACK_SONG):
                raise ValueError(f"Copy generated audio to a source folder before snapshotting {tid}")
            if not own.is_file():
                raise FileNotFoundError(f"Track {tid} has a clip whose recording is missing")
            files[there] = None if recordings.owns(there) and there not in in_git else own.read_bytes()
            if there != name:
                moved[name] = there
        if moved:
            _moved_clips(track, moved)
            if track.get("locked"):
                track["lock_sha256"] = project.compute_track_lock_sha256(root, track)
        scope[tid] = track
    for name in plugin_paths.patch_names({**song, "tracks": scope}):
        path = project.resolve_song_asset(root, name)
        if path.is_file():
            files[name] = path.read_bytes()
    if project.song_json_path(root).read_bytes() != raw or any(
            project.resolve_song_asset(root, rel).read_bytes() != data
            for rel, data in files.items() if data is not None):
        raise RuntimeError("The song changed while saving the snapshot. Retry.")
    def origin(track):
        source = track.get("restored_from") or track["source"]
        return _identity(track), track.get("kind"), project.resolve_song_asset(root, source)

    shared = {tid for tid in tracks if _identity(song["tracks"][tid]) and any(
        other != tid and origin(song["tracks"][other]) == origin(song["tracks"][tid]) for other in song["tracks"])}
    return {**song, "tracks": scope}, files, shared


def save_tracks(root: Path, tracks: list[str], message: str, name: str | None = None) -> dict:
    """Commit the selected tracks under their own revisioned line, leaving the song untouched."""
    root = Path(root).resolve()
    project.require_song_repo(root)
    tracks = _track_ids(tracks)
    message = (message or "").strip()
    if not message or len(message) > 200 or "\n" in message:
        raise ValueError("A one-line snapshot message of up to 200 characters is required")
    display = " ".join((name or " + ".join(tracks)).split())[:60].strip()  # one line of the commit
    line = _line(display)
    reduced, files, shared = _read_scope(root, tracks)
    master = dict(reduced.get("master") or {})
    dropped_reference = bool(master.get("reference"))
    master["reference"] = None
    reduced["master"] = master
    ref_name = SNAPSHOT_REFS + line
    tip = _git_bytes(root, "rev-parse", "--verify", "--quiet", ref_name + "^{commit}", check=False)
    parent = tip.stdout.decode().strip() if tip.returncode == 0 else None
    revision = 1 + (int(_git_bytes(root, "rev-list", "--count", parent).stdout) if parent else 0)
    base = project._git(root, "rev-parse", "--verify", "--quiet", "HEAD", check=False).stdout.strip() or None
    def saved_sha(rel: str) -> str:
        return recordings.digest(root, rel) if files[rel] is None else hashlib.sha256(files[rel]).hexdigest()

    manifest = {
        "format": MANIFEST_FORMAT, "line": line, "name": display, "revision": revision, "message": message,
        "created": project._now_iso(), "tracks": tracks, "base": base, "branch": project.current_branch(root),
        "sources": {tid: {"path": t["source"], "sha256": saved_sha(t["source"]),
                          "identity": _identity(t), "dependencies": _dependencies(t, reduced), "shared": tid in shared,
                          **({"clips": {name: saved_sha(name) for name in project.own_sources(t)}} if project.own_sources(t) else {})}
                    for tid, t in reduced["tracks"].items()},
        "master_reference_dropped": dropped_reference,
    }
    entries = {TRACK_SONG: (json.dumps(reduced, indent=2) + "\n").encode(),
               MANIFEST: (json.dumps(manifest, indent=2) + "\n").encode(),
               **{rel: data for rel, data in files.items() if data is not None}}
    if None in files.values():
        recordings.ignore(root)
    store = project.resolve_song_asset(root, ".pawmusic/versions")
    store.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=store) as tmp:
        index = Path(tmp) / "index"
        lines = []
        for path, data in sorted(entries.items()):
            sha = _git_bytes(root, "hash-object", "-w", "--stdin", data=data).stdout.decode().strip()
            lines.append(f"100644 {sha}\t{path}\n")
        _git_bytes(root, "update-index", "--add", "--index-info", data="".join(lines).encode(), index=index)
        tree = _git_bytes(root, "write-tree", index=index).stdout.decode().strip()
    body = (f"{message}\n\nPaw-Scope: {json.dumps(tracks)}\nPaw-Line: {line}\nPaw-Name: {display}\n"
            f"Paw-Revision: {revision}\n")
    commit = _git_bytes(root, "commit-tree", tree, *(["-p", parent] if parent else []), "-F", "-",
                        data=body.encode()).stdout.decode().strip()
    swap = _git_bytes(root, "update-ref", "-m", "pawmusic track snapshot", ref_name, commit, parent or _NO_COMMIT,
                      check=False)
    if swap.returncode:
        raise RuntimeError("Another snapshot of this line was saved at the same time. Retry.")
    short = project._git(root, "rev-parse", "--short", commit).stdout.strip()
    saved = {"commit": short, "ref": short, "line": line, "line_name": display, "revision": revision,
             "tracks": tracks, "message": message, "scope": "tracks"}
    try:
        saved["preview"] = {k: v for k, v in prepare_pane(root, short).items() if k not in ("peaks", "lanes")}
        if saved["preview"].get("partial"):
            saved["warning"] = "Snapshot saved. Partial preview only. Missing " + ", ".join(saved["preview"]["failed"])
    except Exception as exc:
        saved["warning"] = f"Saved snapshot {short}. Preview unavailable until repaired: {exc}"
    return saved


def _scope_names(line: str) -> list[str]:
    """The tracks of a Paw-Scope line: a JSON list, or the comma list first written."""
    try:
        names = json.loads(line)
    except ValueError:
        names = None
    return names if isinstance(names, list) else [name for name in line.split(",") if name]


def list_snapshots(root: Path) -> dict:
    """Whole-song snapshots on any branch and every revision of every track line, newest first."""
    root = Path(root).resolve()
    project.require_song_repo(root)
    items = []
    log = project._git(root, "log", "--branches", "HEAD", "--date-order", "--format=%h%x1f%cI%x1f%s").stdout
    for line in log.splitlines():
        short, at, subject = line.split("\x1f", 2)
        items.append({"ref": short, "commit": short, "subject": subject, "at": at, "scope": "song"})
    refs = project._git(root, "for-each-ref", "--format=%(refname)", SNAPSHOT_REFS).stdout.split()
    for name in refs:
        history = _git_bytes(root, "log", "--first-parent", "--format=%h%x1f%cI%x1f%B%x1e", name).stdout.decode()
        for record in filter(str.strip, history.split("\x1e")):
            short, at, body = record.strip("\n").split("\x1f", 2)
            subject, _, trailers = body.partition("\n\n")
            fields = dict(re.findall(r"^Paw-([A-Za-z]+): (.*)$", trailers, re.M))
            items.append({"ref": short, "commit": short, "subject": subject.strip(), "at": at, "scope": "tracks",
                          "tracks": _scope_names(fields.get("Scope") or ""),
                          "line": fields.get("Line") or name[len(SNAPSHOT_REFS):], "name": fields.get("Name", ""),
                          "revision": int(fields.get("Revision") or 0)})
    items.sort(key=lambda item: item["at"], reverse=True)
    song = project.load_song(root)
    return {"snapshots": items, "tracks": list(song["tracks"]), "branch": project.current_branch(root)}


def _extract(root: Path, revision: str, dest: Path, scoped: bool, heard: list[str] | None = None) -> None:
    for path in ("midi", "stems", "takes", "renders"):
        (dest / path).mkdir(parents=True, exist_ok=True)
    _unpack(root, dest, revision, heard)
    if scoped:
        (dest / TRACK_SONG).replace(dest / "song.json")
        (dest / MANIFEST).unlink()


def _blob(root: Path, revision: str, rel: str) -> bytes:
    return _git_bytes(root, "cat-file", "blob", f"{revision}:{rel}").stdout


def _scoped(song: dict, tracks: list[str] | None, what: str) -> list[str]:
    available = list(song["tracks"])
    if tracks is None:
        return available
    missing = [tid for tid in tracks if tid not in song["tracks"]]
    if missing:
        raise ValueError(f"{', '.join(missing)} not in {what}")
    return tracks


def _matches(current: dict, snapshot: dict, scope: list[str], shared: set[str]) -> dict[str, tuple[str, str]]:
    """Where each snapshot track lands in the current song: same name, renamed, or added.

    An added track whose name differs from a current one only in case gets a number,
    because a song cannot render two such names.

    A rename keeps provenance and the source file (the one a restored file came
    from, where a restore gave it a new name). Tracks created in the same
    second share provenance, so a rename only counts when exactly one unclaimed
    track has the same provenance, kind and source path, and never for a track in
    ``shared``: a selection snapshot does not hold the tracks it shared them with.
    """
    def key(track):
        return _identity(track), track.get("kind"), track.get("restored_from") or track.get("source")

    out = {}
    loose = [tid for tid in current if tid not in snapshot]
    taken = {name.casefold() for name in current}
    theirs = {name.casefold() for name in snapshot}
    for tid in scope:
        track = snapshot[tid]
        if tid in current:
            out[tid] = (tid, "same")
            continue
        fits = [cur for cur in loose
                if tid not in shared and _identity(track) and key(current[cur]) == key(track)]
        twins = [other for other in snapshot if other not in current and key(snapshot[other]) == key(track)]
        if len(fits) == 1 and len(twins) == 1:
            out[tid] = (fits[0], "renamed")
            continue
        name, number = tid, 1
        while name.casefold() in taken or (name != tid and name.casefold() in theirs):
            number += 1
            name = f"{tid}-{number}"
        taken.add(name.casefold())
        out[tid] = (name, "added")
    return out


def _drop_lost_sends(tid: str, track: dict, returns: set) -> list[str]:
    """Drop sends and send automation aimed at returns the song does not have. Compare and restore share this."""
    auto = track.get("automation") or {}
    automated = auto.get("sends") if isinstance(auto.get("sends"), dict) else {}
    lost = sorted((set(track.get("sends") or {}) | {k for k, points in automated.items() if points}) - returns)
    if not lost:
        return []
    if track.get("sends"):
        track["sends"] = {k: v for k, v in track["sends"].items() if k in returns}
    if isinstance(auto.get("sends"), dict):
        track["automation"] = {**auto, "sends": {k: v for k, v in auto["sends"].items() if k in returns}}
    return [f"{tid}: send to {', '.join(lost)} skipped, that return is not in the current mix"]


def _shared(manifest: dict | None) -> set[str]:
    """The saved tracks that shared their origin with another track of the song."""
    return {tid for tid, info in ((manifest or {}).get("sources") or {}).items() if info.get("shared")}


def _overlay(root: Path, dest: Path, snap: Path, scope: list[str], commit8: str,
             shared: set[str]) -> tuple[dict, list[str]]:
    """Replace the scoped tracks of a working copy with their snapshot versions."""
    song = json.loads((dest / "song.json").read_text(encoding="utf-8"))
    snap_song = json.loads((snap / "song.json").read_text(encoding="utf-8"))
    returns = set(song.get("returns") or {})
    origin, warnings = {}, []
    landing = _matches(song["tracks"], snap_song["tracks"], scope, shared)
    for tid in scope:
        track = dict(snap_song["tracks"][tid])
        if track.get("locked") and project.compute_track_lock_sha256(snap, track) != track.get("lock_sha256"):
            raise ValueError(f"Locked track integrity check failed for {tid}")
        target, how = landing[tid]
        source = project.resolve_song_asset(snap, track["source"])
        rel = f"takes/.compare-{commit8}/{tid}{source.suffix}"
        place = project.resolve_song_asset(dest, rel)
        place.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, place)
        moved = {}
        for number, name in enumerate(project.own_sources(track), 1):
            own = project.resolve_song_asset(snap, name)
            moved[name] = f"takes/.compare-{commit8}/{tid}.clips/{number}{own.suffix}"
            there = project.resolve_song_asset(dest, moved[name])
            there.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(own, there)
        _moved_clips(track, moved)
        for name in plugin_paths.patch_names(track):
            saved = project.resolve_song_asset(snap, name)
            if saved.is_file():
                there = project.resolve_song_asset(dest, name)
                there.parent.mkdir(exist_ok=True)
                shutil.copyfile(saved, there)
        track.update(id=target, source=rel)
        warnings += _drop_lost_sends(tid, track, returns)
        if track.get("locked"):
            track["lock_sha256"] = project.compute_track_lock_sha256(dest, track)
        song["tracks"][target] = track
        origin[target] = {"from": tid, "match": how}
        if how == "renamed":
            warnings.append(f"{tid} is now named {target}; the snapshot replaces {target}")
        elif how == "added":
            named = "" if target == tid else f" named {target}"
            warnings.append(f"{tid} is not in the current song; it plays as an extra track{named}")
    project._write_json(dest / "song.json", song)
    return origin, warnings


def _external(dest: Path, song: dict) -> list | None:
    """What a mix reads besides the song and its sources. None when it cannot be pinned down."""
    try:
        import classic_fx
        import daw

        master = song.get("master") or {}
        chains = [bus.get("chain") for _name, bus in sorted((song.get("returns") or {}).items())]
        deps = [daw._raw_dependencies(track, song) for _tid, track in sorted(song["tracks"].items())]
        deps += [daw._raw_dependencies({"fx": chain}) for chain in [*chains, master.get("fx")] if chain]
        if any(item.get("dynamic_sfz") for item in deps):
            return None
        reference = (master.get("reference") or {}).get("path")
        if reference:
            path = Path(reference)
            if not path.is_absolute():
                path = project.resolve_song_asset(dest, reference)
            deps.append({"reference": project.file_sha256(path)})
        # The older effects and the master limiter are PawMusic's own; two of them run the installed FFmpeg.
        used = [track.get("fx") for track in song["tracks"].values()] + chains + [master.get("fx")]
        made_by = [classic_fx.source_hash()]
        if any(stage["fx"] in classic_fx.FFMPEG_EFFECTS for chain in used if chain for stage in daw._built_in_stages(chain)):
            made_by.append(classic_fx.ffmpeg_version())
        return [deps, *made_by]
    except Exception:
        return None  # the render reports what is missing


def _digest(dest: Path, external: list | None = None) -> str:
    song = json.loads((dest / "song.json").read_text(encoding="utf-8"))
    sources = sorted({name for t in song["tracks"].values() for name in _recordings(t)})
    payload = [(dest / "song.json").read_bytes().decode("utf-8"),
               [(rel, project.file_sha256(project.resolve_song_asset(dest, rel))) for rel in sources]]
    tuned = sorted(tid for tid, t in song["tracks"].items() if project.is_tuned_pluck(t))
    if tuned:
        payload.append(["tuned_pluck", tuned])
    if external:
        payload.append(["external", external])
    return hashlib.sha256(json.dumps(payload, default=str).encode()).hexdigest()


def prepare_pane(root: Path, ref: str, tracks: list[str] | None = None, context: str = "solo",
                 fresh: bool = False) -> dict:
    """Render a snapshot, a part of one, or a part placed into the current mix.

    Reads Git objects and copies working files into a disposable folder. The open
    song, its branch, index and undo history are never written.
    """
    root = Path(root).resolve()
    if context not in CONTEXTS:
        raise ValueError("Choose solo or mix")
    tracks = _track_ids(tracks, required=False)
    manifest, revision = None, None
    if ref != "current":
        revision = _resolve(root, ref)
        manifest = _manifest(root, revision)
        if manifest is None and tracks is None and context == "solo" and not fresh:
            entry = prepare(root, ref)
            for lane in entry["lanes"]:
                lane.update({"from": lane["id"], "match": "same"})
            available = list(json.loads(_blob(root, revision, "song.json"))["tracks"])
            return {**entry, "scope": {"kind": "song", "ref": ref, "tracks": None, "context": "solo"}, "warnings": [],
                    "available": available}
    store = project.resolve_song_asset(root, ".pawmusic/versions")
    store.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=store) as tmp:
        snap = Path(tmp) / "snapshot"
        if revision:
            _extract(root, revision, snap, manifest is not None, tracks)
        else:
            for path in ("midi", "stems", "takes", "renders"):
                (snap / path).mkdir(parents=True, exist_ok=True)
            _working_copy(root, snap, tracks if context == "solo" else None)
        snap_song = json.loads((snap / "song.json").read_text(encoding="utf-8"))
        _rebase_legacy_paths(root, snap, snap_song)
        what = "this snapshot" if revision else "the working song"
        scope = _scoped(snap_song, tracks, what)
        available = list(snap_song["tracks"])
        warnings, origin = [], {}
        if manifest:
            for tid in scope:
                recorded = (manifest.get("sources") or {}).get(tid, {}).get("dependencies")
                if recorded and recorded != _dependencies(snap_song["tracks"][tid], snap_song):
                    warnings.append(f"{tid}: the installed instrument or effect changed since this snapshot")
        if context == "mix" and (manifest or tracks is not None) and revision:
            dest = Path(tmp) / "song"
            for path in ("midi", "stems", "takes", "renders"):
                (dest / path).mkdir(parents=True, exist_ok=True)
            # The tracks the snapshot replaces need no working file: they are not heard.
            working = json.loads((root / "song.json").read_text(encoding="utf-8"))
            landing = _matches(working["tracks"], snap_song["tracks"], scope, _shared(manifest))
            replaced = {target for target, _how in landing.values()}
            _working_copy(root, dest, [tid for tid in working["tracks"] if tid not in replaced])
            current = json.loads((dest / "song.json").read_text(encoding="utf-8"))
            _rebase_legacy_paths(root, dest, current)
            origin, more = _overlay(root, dest, snap, scope, revision[:8], _shared(manifest))
            warnings += more
        else:
            dest = snap
            # The current mix is the whole working song, whichever tracks are selected.
            shown = list(snap_song["tracks"]) if context == "mix" and not revision else scope
            song = dict(snap_song, tracks={tid: snap_song["tracks"][tid] for tid in shown})
            key = ((song.get("master") or {}).get("sidechain") or {}).get("key_track")
            if key and key not in song["tracks"] and set((song["master"]["sidechain"].get("targets") or {})) & set(scope):
                warnings.append(f"Ducking from {key} is off: {key} is not in this selection")
            if len(shown) < len(snap_song["tracks"]):
                project._write_json(dest / "song.json", song)
            origin = {tid: {"from": tid, "match": "same"} for tid in scope}
        external = _external(dest, json.loads((dest / "song.json").read_text(encoding="utf-8")))
        assembled = _digest(dest, external)
        record = store / f"pane-{assembled}-{_engine()}.json"
        entry = None
        if record.is_file() and not fresh and external is not None:
            try:
                entry = json.loads(record.read_text(encoding="utf-8"))
                if project.file_sha256(audio_path(root, entry["audio"])) != entry["audio"] or "lanes" not in entry:
                    entry = None
            except (KeyError, TypeError, ValueError, FileNotFoundError):
                entry = None
        if entry is None:
            entry = _mix(root, dest)
            if not entry["partial"]:
                project._write_json(record, entry)
    for lane in entry["lanes"]:
        lane.update(origin.get(lane["id"], {"from": lane["id"], "match": "current"}))
    entry["scope"] = {"kind": "tracks" if manifest else ("song" if revision else "working"), "ref": ref,
                      "tracks": None if tracks is None and not manifest else scope, "context": context}
    entry["assembled"] = assembled
    entry["warnings"] = warnings
    entry["available"] = available
    if manifest:
        entry["snapshot"] = {k: manifest.get(k) for k in ("name", "line", "revision", "message", "created", "tracks")}
    return entry


def _restorable_blob(root: Path, revision: str, rel: str, manifest: dict | None, tid: str) -> bytes | None:
    """A source as the version has it, or None for a recording kept outside Git that is still there."""
    if not recordings.owns(rel) or _git_bytes(root, "cat-file", "-e", f"{revision}:{rel}", check=False).returncode == 0:
        return _blob(root, revision, rel)
    if manifest:
        row = (manifest.get("sources") or {}).get(tid, {})
        sha = (row.get("clips") or {}).get(rel) or row.get("sha256")
    else:
        sha = json.loads(_blob(root, revision, recordings.LIST)).get(rel, {}).get("sha256")
    path = project.resolve_song_asset(root, rel)
    if not path.is_file():
        raise FileNotFoundError(f"Recording {path.name} is missing from this song's recordings folder. "
                                "Copy it back and try again; nothing was changed.")
    if sha and recordings.digest(root, rel) != sha:
        raise ValueError(f"Recording {path.name} was changed by another program since this version was saved; "
                         "nothing was changed.")
    return None


def _with_sounds(track: dict, patches: dict[str, bytes]) -> dict:
    """A copy of a version's track with its saved plug-in sounds in it, as a lock is made over them."""
    out = copy.deepcopy(track)
    for holder in plugin_paths.holders(out):
        sha256 = holder["state"].get("sha256")
        saved = patches.get(plugin_paths.patch_name(sha256)) if isinstance(sha256, str) else None
        if saved is not None:
            holder["state"]["data"] = base64.b64encode(saved).decode("ascii")
    return out


@project._song_write
def restore_scope(root: Path, ref: str, tracks: list[str]) -> dict:
    """Bring chosen tracks back from any snapshot as one undoable edit. Nothing else changes."""
    import midi_ops

    root = Path(root).resolve()
    tracks = _track_ids(tracks)
    revision = _resolve(root, ref)
    manifest = _manifest(root, revision)
    snap_song = json.loads(_blob(root, revision, TRACK_SONG if manifest else "song.json"))
    _scoped(snap_song, tracks, "this snapshot")
    current = project.load_song(root)
    plan = []
    landing = _matches(current["tracks"], snap_song["tracks"], tracks, _shared(manifest))
    for tid in tracks:
        track = dict(snap_song["tracks"][tid])
        target, how = landing[tid]
        existing = current["tracks"].get(target)
        if existing and existing.get("locked"):
            raise PermissionError(f"Track '{target}' is locked; unlock it before restoring.")
        source_rel = track["source"]
        if Path(source_rel).is_absolute():
            source_rel = project.resolve_song_asset(root, source_rel).relative_to(root).as_posix()
        data = _restorable_blob(root, revision, source_rel, manifest, tid)
        patches = {}
        for name in plugin_paths.patch_names(track):
            here = project.resolve_song_asset(root, name)
            held = here.read_bytes() if here.is_file() else None
            if held is not None and plugin_paths.patch_name(hashlib.sha256(held).hexdigest()) == name:
                patches[name] = held
            elif not _git_bytes(root, "cat-file", "-e", f"{revision}:{name}", check=False).returncode:
                patches[name] = _blob(root, revision, name)
        takes = {name: _restorable_blob(root, revision, name, manifest, tid) for name in project.own_sources(track)}
        plan.append((tid, target, how, track, source_rel, data, existing, patches, takes))
    scratch = project.resolve_song_asset(root, ".pawmusic")
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        for index, (tid, _, _, track, source_rel, data, _, patches, takes) in enumerate(plan):
            if track.get("locked"):
                probe = Path(tmp) / str(index)  # never the track's name, which may be a path
                held = {source_rel: data, **takes}
                if all(saved is None for saved in held.values()):
                    probe = root  # recordings kept outside Git are checked where they are, and nothing is written there
                else:
                    for name, saved in held.items():
                        if saved is None:
                            recordings.link(root / name, project.resolve_song_asset(probe, name))
                        else:
                            project._write_bytes(project.resolve_song_asset(probe, name), saved)
                sounded = _with_sounds(track, patches)
                if project.compute_track_lock_sha256(probe, sounded, source=source_rel) != track.get("lock_sha256"):
                    raise ValueError(f"Locked track integrity check failed for {tid}")
    # Compared as files, not strings: two tracks can name one file in different ways.
    used = {tid: (root / t["source"]).resolve() for tid, t in current["tracks"].items()}
    writes, restored = {}, []

    def beside(source_rel: str, data: bytes, folder: str) -> str:
        """A free name in `folder` for a restored file, or one that already holds these bytes."""
        stem, suffix = Path(source_rel).stem, Path(source_rel).suffix
        n = 0
        while True:
            place = f"{folder}/{stem}-{revision[:8]}{'-' + str(n) if n else ''}{suffix}"
            here = project.resolve_song_asset(root, place)
            # Compared without case: on Windows those are one file.
            taken = {str(path).casefold() for path in used.values()}
            taken.update(str(project.resolve_song_asset(root, key)).casefold()
                         for key in writes if isinstance(key, str))
            if str(here).casefold() not in taken and (not here.exists() or here.read_bytes() == data):
                break
            n += 1
        if not here.exists():
            writes[place] = data
        return place

    for tid, target, how, track, source_rel, data, existing, patches, takes in plan:
        for name, saved in patches.items():
            there = project.resolve_song_asset(root, name)
            if not there.is_file() or there.read_bytes() != saved:
                writes[name] = saved
        place = source_rel
        here = project.resolve_song_asset(root, place)
        # Only a MIDI file may be rewritten where it is, as every MIDI edit does and undo
        # reverses. A recording is never written over.
        journaled = (track.get("kind") == "midi" and place.startswith("midi/")
                     and Path(place).suffix.lower() in (".mid", ".midi"))
        owners = [other for other, path in used.items()
                  if path == here or (path.exists() and here.exists() and path.samefile(here))]
        mine = used.get(target) if existing is not None and existing.get("kind") == track.get("kind") else None
        in_place = (existing is not None and existing["source"] == place and existing.get("kind") == track.get("kind")
                    and owners == [target] and journaled)
        if data is None or here.is_file() and here.read_bytes() == data:
            pass
        elif mine is not None and mine.is_file() and mine.read_bytes() == data:
            place = existing["source"]  # an earlier restore already put it there
        elif in_place:
            if here.exists():
                midi_ops.refuse_unwritable(here, here.stat())
            writes[place] = data
        else:
            place = beside(source_rel, data, "midi" if track.get("kind") == "midi" else f"takes/restored/{revision[:8]}")
        # A clip's recording is never written over either.
        moved = {}
        for name, saved in takes.items():
            held = project.resolve_song_asset(root, name)
            if saved is not None and not (held.is_file() and held.read_bytes() == saved):
                moved[name] = beside(name, saved, f"takes/restored/{revision[:8]}")
        _moved_clips(track, moved)
        restored.append({"track": target, "from": tid, "match": how, "source": place})
        if place != source_rel:
            track["restored_from"] = track.get("restored_from") or source_rel
        track.update(id=target, source=place)
        plan_track = track
        writes.setdefault(("track", target), plan_track)
    renamed_apart = [f"{tid} is restored as {target}: another track already has that name in a different case"
                     for tid, target, how, *_ in plan if how == "added" and target != tid]
    label = "Restore " + ", ".join(r["track"] for r in restored) + " from " + (
        f"{manifest['name']} r{manifest['revision']}" if manifest else revision[:8])
    warnings = renamed_apart
    before = project.song_json_path(root).read_bytes()
    with project.edit_transaction(root, label):
        song = project.load_song(root)
        returns = set(song.get("returns") or {})
        for key, value in writes.items():
            if isinstance(key, str):
                project._write_bytes(project.resolve_song_asset(root, key), value)
        for key, track in writes.items():
            if isinstance(key, tuple):
                warnings += _drop_lost_sends(key[1], track, returns)
                if track.get("locked"):
                    track["lock_sha256"] = project.compute_track_lock_sha256(root, track)
                song["tracks"][key[1]] = track
        project.save_song(root, song)
    # Restoring what is already there records no step, so Undo would reach the edit before it.
    # A patch file put back is not part of the song Undo steps through.
    changed = any(isinstance(key, str) and not key.startswith(plugin_paths.PATCHES + "/") for key in writes) or project.song_json_path(root).read_bytes() != before
    return {"restored": restored, "commit": revision[:8], "label": label, "undo": changed, "warnings": warnings}


def bridge_snapshot(root: Path, args: dict) -> dict:
    return save_tracks(root, args.get("tracks"), args.get("message") or "", args.get("name"))


def bridge_list(root: Path, args: dict) -> dict:
    return list_snapshots(root)


def bridge_prepare(root: Path, args: dict) -> dict:
    entry = prepare_pane(root, args.get("ref") or "", args.get("tracks"), args.get("context") or "solo",
                         fresh=args.get("fresh") is True)
    return entry if args.get("bpm") is None else at_tempo(root, entry, args["bpm"])


def at_tempo(root: Path, entry: dict, bpm: float) -> dict:
    """The same prepared mix played at another tempo with its pitch kept, so columns
    heard together stay on the same beat. Writes only a cached mix object."""
    import soundfile as sf
    import daw
    import timing

    root = Path(root).resolve()
    bpm = timing.check_bpm(bpm)
    source_bpm = float(entry["bpm"])
    if math.isclose(bpm, source_bpm, rel_tol=0, abs_tol=1e-9):
        return entry
    store = project.resolve_song_asset(root, ".pawmusic/versions")
    store.mkdir(parents=True, exist_ok=True)
    key = json.dumps([entry["audio"], source_bpm, bpm, _engine()])
    record = store / f"tempo-{hashlib.sha256(key.encode()).hexdigest()}.json"
    made = None
    if record.is_file():
        try:
            made = json.loads(record.read_text(encoding="utf-8"))
            if "peaks" not in made or project.file_sha256(audio_path(root, made["audio"])) != made["audio"]:
                made = None
        except (KeyError, TypeError, ValueError, FileNotFoundError):
            made = None
    if made is None:
        audio, rate = sf.read(str(audio_path(root, entry["audio"])), always_2d=True, dtype="float32")
        length = max(1, round(len(audio) * source_bpm / bpm))
        # Every beat is an anchor, so each beat lands exactly on the new grid even without a clear transient.
        beat = rate * 60 / source_bpm
        src = [0.0, *(k * beat for k in range(1, int(len(audio) / beat) + 1) if k * beat < len(audio) - 1), float(len(audio))]
        dst = [*(point * source_bpm / bpm for point in src[:-1]), float(length)]
        stretched = timing.warp(audio, src, dst, rate)
        handle, name = tempfile.mkstemp(dir=store, suffix=".wav")
        os.close(handle)
        tmp = Path(name)
        try:
            sf.write(str(tmp), stretched, rate, subtype="FLOAT")
            digest = project.file_sha256(tmp)
            target = project.resolve_song_asset(root, f".pawmusic/objects/{digest}.wav")
            target.parent.mkdir(parents=True, exist_ok=True)
            project.publish(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        # Stretching moves peaks and loudness, so both are read from what will be heard.
        lufs = daw._measure_loudness(stretched)["lufs"] if length / rate >= 0.4 else None
        if lufs is not None and (lufs <= -70 or not math.isfinite(lufs)):
            lufs = None
        made = {"audio": digest, "seconds": length / rate, "peaks": _peaks(target), "lufs": lufs}
        project._write_json(record, made)
    return {**entry, **made, "bpm": bpm, "sourceBpm": source_bpm}


def bridge_restore(root: Path, args: dict) -> dict:
    return restore_scope(root, args.get("ref") or "", args.get("tracks"))
