"""Local client for PawMusic's persistent Colab/remote GPU worker."""

from __future__ import annotations

import argparse
import atexit
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import subprocess as sp
from child_process import open_child, run_child
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from uuid import uuid4

import daw
import project
import recordings
from layout import ROOT

DEFAULT_LOCAL_STATE = ROOT / "work/worker_state.json"


def _parse_state_file(path: Path) -> tuple[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") != "running":
        raise RuntimeError(f"Worker state at {path} is not running (status={data.get('status')!r})")
    url = data.get("url")
    token = data.get("token")
    if not url or not token:
        raise ValueError(f"Incomplete worker state in {path}")
    return str(url).rstrip("/"), str(token)


_DISCOVERY_HINT = "Run 'paw remote start', pass --state-file or set PAWMUSIC_WORKER_STATE."


def _gdrive_probe(*args: str) -> sp.CompletedProcess[str]:
    """Run a discovery gdrive call under the shared bound, failing cleanly."""
    try:
        return run_child(
            ["gdrive", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=GDRIVE_TIMEOUT_S,
        )
    except sp.TimeoutExpired:
        raise RuntimeError(
            f"gdrive {' '.join(args[:2])} timed out after {GDRIVE_TIMEOUT_S:g}s. {_DISCOVERY_HINT}"
        ) from None


def _discover_via_gdrive() -> tuple[str, str] | None:
    cp = _gdrive_probe("readonly", "search", "--name-exact", "worker_state.json", "--json")
    if cp.returncode != 0 or not cp.stdout.strip():
        return None
    try:
        items = json.loads(cp.stdout)
    except json.JSONDecodeError:
        return None
    if isinstance(items, dict):
        items = items.get("files") or items.get("items") or []
    candidates = [it for it in items if not it.get("trashed")]
    if not candidates:
        return None
    candidates.sort(key=lambda x: x.get("modifiedTime", ""), reverse=True)
    file_id = candidates[0].get("id")
    if not file_id:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "worker_state.json"
        dl = _gdrive_probe("readonly", "download", file_id, "--out", str(out))
        if dl.returncode != 0 or not out.is_file():
            return None
        return _parse_state_file(out)


def discover_worker(
    url: str | None = None,
    token: str | None = None,
    state_file: Path | None = None,
) -> tuple[str, str]:
    if url is not None or token is not None:
        if not url or not token:
            raise ValueError("A worker address needs both a URL and a token. Nothing was sent.")
        return url.rstrip("/"), token
    env_url = os.environ.get("PAWMUSIC_REMOTE_URL", "").strip()
    env_tok = os.environ.get("PAWMUSIC_REMOTE_TOKEN", "").strip()
    if env_url and env_tok:
        return env_url.rstrip("/"), env_tok
    if state_file is not None:
        return _parse_state_file(Path(state_file))
    env_state = os.environ.get("PAWMUSIC_WORKER_STATE", "").strip()
    if env_state:
        return _parse_state_file(Path(env_state))
    local_err: RuntimeError | None = None
    if DEFAULT_LOCAL_STATE.is_file():
        try:
            return _parse_state_file(DEFAULT_LOCAL_STATE)
        except RuntimeError as exc:
            local_err = exc
    found = _discover_via_gdrive()
    if found is not None:
        return found
    msg = f"No remote worker discovered. {_DISCOVERY_HINT}"
    if local_err is not None:
        msg += f" (local state ignored: {local_err})"
    raise RuntimeError(msg)


POLL_S = 1.0
# A dropped answer is asked for again, with pauses that double from a second to half a minute. Eight in a
# row are about a minute and a half without an answer.
MAX_DROPPED = 8


class WorkerAway(RuntimeError):
    """A gateway or tunnel answered for the worker: worth asking again."""


_DROPPED = (OSError, http.client.HTTPException, json.JSONDecodeError, WorkerAway)


def _pending(root: Path, *what: Any) -> Path:
    """Where a song notes a job it has asked a worker for and not yet installed."""
    key = hashlib.sha256(json.dumps(what, sort_keys=True).encode("utf-8")).hexdigest()[:32]
    return root / ".paw_cache" / "remote" / (key + ".json")


def _read_pending(path: Path | None, worker: str) -> dict[str, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path else {}
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("worker") != worker:
        return {}
    # These go into a request's address, and a song folder can come from someone else.
    return {key: value for key, value in data.items()
            if key in ("job_id", "request_id") and isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value)}


def _note_pending(path: Path | None, data: dict[str, str]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    project._write_bytes(path, json.dumps(data).encode("utf-8"))


class RemoteClient:
    def __init__(self, base_url: str, token: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.pause_s = 1.0
        self.reconnect = None  # set for a worker behind a tunnel this client can open again
        host = (urllib.parse.urlparse(self.base_url).hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        else:
            self._opener = urllib.request.build_opener()

    def _request(
        self,
        method: str,
        route: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[bytes, dict[str, str]]:
        hdrs = {"Authorization": f"Bearer {self.token}"}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(f"{self.base_url}{route}", data=body, headers=hdrs, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                resp_hdrs = {k.lower(): v for k, v in resp.headers.items()}
                return resp.read(), resp_hdrs
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                msg = json.loads(raw).get("error", raw)
            except Exception:
                msg = raw
            if exc.code in (401, 403):
                raise PermissionError(f"HTTP {exc.code}: {msg}") from exc
            if exc.code in (502, 503, 504):
                raise WorkerAway(f"HTTP {exc.code}: {msg}") from exc
            raise RuntimeError(f"HTTP {exc.code}: {msg}") from exc

    def _json(self, method: str, route: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        hdrs = {"Content-Type": "application/json"} if payload is not None else {}
        raw, _ = self._request(method, route, body=body, headers=hdrs)
        return json.loads(raw.decode("utf-8"))

    def _patient(self, ask, deadline: float):
        """`ask` again after a dropped answer. Only for requests that start nothing."""
        dropped = 0
        while True:
            try:
                return ask()
            except PermissionError:
                raise
            except _DROPPED as exc:
                dropped += 1
                if dropped >= MAX_DROPPED or time.monotonic() >= deadline:
                    raise ConnectionError(
                        f"The worker stopped answering ({exc}). Ask for the same thing again to fetch what it made; "
                        "it is not generated a second time while the worker runs."
                    ) from exc
                time.sleep(min(2 ** (dropped - 1), 30) * self.pause_s)
                if dropped >= 2 and self.reconnect:
                    try:
                        self.reconnect()
                    except (OSError, RuntimeError, sp.SubprocessError):
                        pass  # the next ask fails and is counted

    def health(self) -> dict[str, Any]:
        return self._json("GET", "/health")

    def models(self) -> dict[str, Any]:
        return self._json("GET", "/models")

    def load_engine(self, engine: str) -> dict[str, Any]:
        return self._json("POST", "/models/load", {"engine": engine})

    def unload_engine(self, engine: str) -> dict[str, Any]:
        return self._json("POST", "/models/unload", {"engine": engine})

    def upload_file(self, path: Path) -> dict[str, Any]:
        data = path.read_bytes()
        raw, _ = self._request(
            "POST",
            "/uploads",
            body=data,
            headers={"X-Filename": path.name, "Content-Type": "application/octet-stream"},
        )
        return json.loads(raw.decode("utf-8"))

    def run_job(
        self,
        role: str,
        engine: str,
        params: dict[str, Any],
        upload_ids: list[str] | None = None,
        allow_conditional: bool = False,
        allow_noncommercial: bool = False,
        poll_interval: float = POLL_S,
        timeout_s: float = 1800.0,
        keep: Path | None = None,
    ) -> dict[str, Any]:
        """Run one job. With `keep`, its number is written there first, so asking again after a lost answer
        fetches the same job instead of paying for another."""
        deadline = time.monotonic() + timeout_s
        worker = hashlib.sha256(self.token.encode("utf-8")).hexdigest()[:16]
        noted = _read_pending(keep, worker)
        job = None
        if "job_id" in noted:
            try:
                job = self._patient(lambda: self._json("GET", f"/jobs/{noted['job_id']}"), deadline)
            except RuntimeError as exc:
                if not str(exc).startswith("HTTP 404"):
                    raise
            if job and job.get("status") == "failed":
                job = None
        if job is None:
            # The same request number again only when its answer was lost: the worker then returns that job.
            request_id = noted["request_id"] if "request_id" in noted and "job_id" not in noted else uuid4().hex
            _note_pending(keep, {"worker": worker, "request_id": request_id})
            job = self._json(
                "POST",
                "/jobs",
                {
                    "role": role,
                    "engine": engine,
                    "params": params,
                    "upload_ids": upload_ids or [],
                    "allow_conditional": allow_conditional,
                    "allow_noncommercial": allow_noncommercial,
                    "request_id": request_id,
                },
            )
            _note_pending(keep, {"worker": worker, "request_id": request_id, "job_id": job["job_id"]})
        job_id = job["job_id"]
        while True:
            if job.get("status") == "succeeded":
                return job
            if job.get("status") == "failed":
                if keep:
                    keep.unlink(missing_ok=True)
                raise RuntimeError(f"Remote job {job_id} failed: {job.get('error')}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Remote job {job_id} timed out after {timeout_s}s")
            time.sleep(poll_interval)
            job = self._patient(lambda: self._json("GET", f"/jobs/{job_id}"), deadline)

    def download_artifact(self, artifact_id: str, dest: Path) -> dict[str, Any]:
        data, hdrs = self._patient(lambda: self._request("GET", f"/artifacts/{artifact_id}"), time.monotonic() + 600.0)
        actual_sha = hashlib.sha256(data).hexdigest()
        expected_sha = hdrs.get("x-sha256")
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(f"Artifact SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        project._write_bytes(dest, data)
        return {"path": str(dest), "bytes": len(data), "sha256": actual_sha}

    def shutdown(self) -> dict[str, Any]:
        return self._json("POST", "/shutdown", {})


def _client_from_args(args: argparse.Namespace) -> RemoteClient:
    url, tok = getattr(args, "url", None), getattr(args, "token", None)
    if url is not None or tok is not None:
        return RemoteClient(*discover_worker(url, tok), timeout=120.0)
    url, tok = discover_worker(state_file=args.state_file)
    tunnel = None
    if not (os.getenv("PAWMUSIC_REMOTE_URL") and os.getenv("PAWMUSIC_REMOTE_TOKEN")):
        st_path = Path(args.state_file) if args.state_file else (
            Path(os.environ["PAWMUSIC_WORKER_STATE"]) if os.environ.get("PAWMUSIC_WORKER_STATE") else DEFAULT_LOCAL_STATE
        )
        if st_path.is_file():
            st = json.loads(st_path.read_text(encoding="utf-8"))
            if st.get("status") == "running" and st.get("session"):
                key_path = Path(st["ssh_key"]) if st.get("ssh_key") else _ensure_colab_ssh_key()
                # The tunnel's ProxyCommand runs through a shell. The program is never taken from the file,
                # and a key path the shell would read more into is not used.
                if set(key_path.as_posix()) & set('"$`%\r\n'):
                    raise ValueError("The saved worker state names an unusable SSH key path. Start the Colab worker again.")

                def tunnel() -> str:
                    local_port = _pick_free_port()
                    _start_ssh_tunnel(
                        "colab",
                        st["session"],
                        key_path,
                        local_port,
                        remote_port=8765,
                        log_path=st_path.parent / "ssh_tunnel.log",
                    )
                    return f"http://127.0.0.1:{local_port}"

                url = tunnel()
    client = RemoteClient(url, tok, timeout=120.0)
    if tunnel:
        client.reconnect = lambda: setattr(client, "base_url", tunnel())
    return client


def _install_take(client, root, song, track_id, job, provenance, *, kind="stem", **options):
    """Publish a new take without overwriting media referenced by an older edit."""
    if not track_id or track_id in (".", "..") or re.search(r'[<>:"/\\|?*\x00-\x1f]', track_id):
        raise ValueError("Invalid generated track name")
    folder, ext = ("stems", ".wav") if kind == "stem" else ("midi", ".mid")
    destination = project.resolve_song_asset(root, f"{folder}/{track_id}{ext}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / ("take" + ext)
        download = client.download_artifact(job["artifacts"][0]["artifact_id"], staged)
        current = project.assert_unlocked(root, track_id)
        if current["tracks"].get(track_id) != song["tracks"].get(track_id):
            raise RuntimeError("The track changed during generation. No take was replaced.")
        if kind == "stem":
            destination = root / recordings.keep(root, staged, track_id)
        elif destination.exists() or destination.is_symlink():
            destination = destination.with_name(f"{track_id}-{uuid4().hex[:12]}{ext}")
        with project.edit_transaction(root, "New take"):
            if kind != "stem":
                with destination.open("xb") as target, staged.open("rb") as source:
                    shutil.copyfileobj(source, target)
            provenance["artifact_sha256"] = download["sha256"]
            track = project.add_track(root, track_id, kind, destination.relative_to(root).as_posix(),
                                      provenance=provenance, overwrite=True, **options)
    return {"track": track, "job": job, "download": {**download, "path": str(destination)}}


def remote_lego(
    client: RemoteClient,
    song_dir: Path,
    track_id: str,
    instrument: str,
    prompt: str,
    source_mix: Path | None = None,
    engine: str = "acestep-1.5-xl-base",
    start_s: float = 0.0,
    end_s: float = -1.0,
    bpm: float | None = None,
    seed: int = 42,
    steps: int = 50,
    gain_db: float = 0.0,
    pan: float = 0.0,
) -> dict[str, Any]:
    root = Path(song_dir).resolve()
    song = project.assert_unlocked(root, track_id)

    if source_mix is None:
        receipt = daw.render_song(root, tag="_conditioning", encode_flac=False, measure_loudness=False)
        mix_path = Path(receipt["master_wav"])
    else:
        mix_path = Path(source_mix)

    params = {
        "track_name": instrument,
        "prompt": prompt,
        "repainting_start": float(start_s),
        "repainting_end": float(end_s),
        "bpm": float(bpm or song["bpm"]),
        "key": song.get("key", ""),
        "seed": int(seed),
        "steps": int(steps),
    }
    keep = _pending(root, "lego", engine, track_id, params, project.file_sha256(mix_path))
    up = client.upload_file(mix_path)
    job = client.run_job(role="lego", engine=engine, params=params, upload_ids=[up["upload_id"]], keep=keep)
    prov = {
        "origin": "remote",
        "role": "lego",
        "engine": job["engine"],
        "license": job["license"],
        "commercial_ok": job["commercial_ok"],
        "instrument": instrument,
        "prompt": prompt,
        "seed": int(seed),
        "job_id": job["job_id"],
    }
    out = _install_take(client, root, song, track_id, job, prov, gain_db=gain_db, pan=pan)
    keep.unlink(missing_ok=True)
    return out


def remote_repaint(
    client: RemoteClient,
    song_dir: Path,
    track_id: str,
    start_s: float,
    end_s: float,
    prompt: str,
    engine: str = "acestep-1.5-xl-base",
    seed: int = 42,
    steps: int = 50,
) -> dict[str, Any]:
    root = Path(song_dir).resolve()
    song = project.assert_unlocked(root, track_id)
    track = project.get_track(song, track_id)
    if track["kind"] != "stem":
        raise ValueError(f"Track '{track_id}' is kind={track['kind']}; repaint requires an audio stem track")
    src_path = project.resolve_song_asset(root, track["source"])
    original = project.file_sha256(src_path)
    # Tracks and their clips: the master's reference may lie outside the song.
    if any(row["track"] is not None and (row["track"] != track_id or row["clip"]) and project.resolve_song_asset(root, row["path"]) == src_path
           for row in project.song_recordings(song)):
        raise ValueError("Repaint needs a separate audio file for this track")

    params = {
        "prompt": prompt,
        "repainting_start": float(start_s),
        "repainting_end": float(end_s),
        "bpm": float(song["bpm"]),
        "key": song.get("key", ""),
        "seed": int(seed),
        "steps": int(steps),
    }
    keep = _pending(root, "repaint", engine, track_id, params, original)
    up = client.upload_file(src_path)
    job = client.run_job(role="repaint", engine=engine, params=params, upload_ids=[up["upload_id"]], keep=keep)
    art = job["artifacts"][0]
    prov = {
        "origin": "remote",
        "role": "repaint",
        "engine": job["engine"],
        "license": job["license"],
        "commercial_ok": job["commercial_ok"],
        "prompt": prompt,
        "repaint_window_s": [float(start_s), float(end_s)],
        "seed": int(seed),
        "job_id": job["job_id"],
    }
    current = project.assert_unlocked(root, track_id)
    if current["tracks"][track_id] != track or project.file_sha256(src_path) != original:
        raise RuntimeError("The source changed during repaint. No audio was replaced.")
    with recordings.new(root, track_id) as made:
        dl = client.download_artifact(art["artifact_id"], made.path)
    dl["path"] = str(root / made.rel)
    with project.edit_transaction(root, "Repaint"):
        if project.load_song(root)["tracks"].get(track_id) != track:
            raise RuntimeError("The source changed during repaint. No audio was replaced.")
        prov["artifact_sha256"] = dl["sha256"]
        updated = project.update_track(root, track_id, source=made.rel, provenance=prov)
    keep.unlink(missing_ok=True)
    return {"track": updated, "job": job, "download": dl}


def remote_generate(
    client: RemoteClient,
    song_dir: Path,
    track_id: str,
    prompt: str,
    duration: float = 30.0,
    engine: str = "acestep-1.5-xl-base",
    seed: int = 42,
    steps: int = 50,
    allow_conditional: bool = False,
    allow_noncommercial: bool = False,
) -> dict[str, Any]:
    root = Path(song_dir).resolve()
    song = project.assert_unlocked(root, track_id)
    params = {
        "prompt": prompt,
        "duration": float(duration),
        "bpm": float(song["bpm"]),
        "key": song.get("key", ""),
        "seed": int(seed),
        "steps": int(steps),
    }
    keep = _pending(root, "generate", engine, track_id, params)
    job = client.run_job(
        role="generate",
        engine=engine,
        params=params,
        allow_conditional=allow_conditional,
        allow_noncommercial=allow_noncommercial,
        keep=keep,
    )
    prov = {
        "origin": "remote",
        "role": "generate",
        "engine": job["engine"],
        "license": job["license"],
        "commercial_ok": job["commercial_ok"],
        "prompt": prompt,
        "seed": int(seed),
        "job_id": job["job_id"],
    }
    out = _install_take(client, root, song, track_id, job, prov)
    keep.unlink(missing_ok=True)
    return out


def remote_transcribe(
    client: RemoteClient,
    song_dir: Path,
    input_audio: Path,
    track_id: str,
    engine: str = "basic-pitch",
    synth: str = "pluck",
) -> dict[str, Any]:
    root = Path(song_dir).resolve()
    song = project.assert_unlocked(root, track_id)
    keep = _pending(root, "transcribe", engine, track_id, synth, project.file_sha256(Path(input_audio)))
    up = client.upload_file(Path(input_audio))
    job = client.run_job(role="transcribe", engine=engine, params={}, upload_ids=[up["upload_id"]], keep=keep)
    prov = {
        "origin": "remote",
        "role": "transcribe",
        "engine": job["engine"],
        "license": job["license"],
        "commercial_ok": job["commercial_ok"],
        "source_audio": str(input_audio),
        "job_id": job["job_id"],
    }
    out = _install_take(client, root, song, track_id, job, prov, kind="midi",
                        engine={"type": "synth", "name": synth, "preset": None, "params": {}})
    keep.unlink(missing_ok=True)
    return out


def remote_midi_gen(
    client: RemoteClient,
    song_dir: Path,
    track_id: str,
    prompt: str,
    engine: str = "moonbeam",
    synth: str = "pluck",
    seed: int = 42,
) -> dict[str, Any]:
    root = Path(song_dir).resolve()
    song = project.assert_unlocked(root, track_id)
    params = {"prompt": prompt, "bpm": float(song["bpm"]), "key": song.get("key", ""), "seed": int(seed)}
    keep = _pending(root, "midi_generate", engine, track_id, params)
    job = client.run_job(role="midi_generate", engine=engine, params=params, keep=keep)
    prov = {
        "origin": "remote",
        "role": "midi_generate",
        "engine": job["engine"],
        "license": job["license"],
        "commercial_ok": job["commercial_ok"],
        "prompt": prompt,
        "seed": int(seed),
        "job_id": job["job_id"],
    }
    out = _install_take(client, root, song, track_id, job, prov, kind="midi",
                        engine={"type": "synth", "name": synth, "preset": None, "params": {}})
    keep.unlink(missing_ok=True)
    return out


GDRIVE_TIMEOUT_S = 120.0


def _gdrive_run(*args: str) -> str:
    last_err = ""
    for attempt in range(5):
        try:
            cp = run_child(
                ["gdrive", *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=GDRIVE_TIMEOUT_S,
            )
        except sp.TimeoutExpired:
            raise RuntimeError(f"gdrive {' '.join(args)} timed out after {GDRIVE_TIMEOUT_S:g}s") from None
        if cp.returncode == 0:
            return cp.stdout.strip()
        last_err = cp.stderr or cp.stdout
        if "RATE_LIMIT_EXCEEDED" in last_err or "rateLimitExceeded" in last_err:
            time.sleep(min(20.0, 5.0 * (attempt + 1)))
            continue
        raise RuntimeError(f"gdrive {' '.join(args)} failed: {last_err}")
    raise RuntimeError(f"gdrive {' '.join(args)} failed after retries: {last_err}")


def _gdrive_json(*args: str) -> Any:
    out = _gdrive_run(*args, "--json")
    return json.loads(out) if out else {}


def _gdrive_find(name: str, parent_id: str | None = None, folder_only: bool = False) -> list[dict[str, Any]]:
    args = ["readonly", "search", "--name-exact", name]
    if parent_id:
        args.extend(["--parent-id", parent_id])
    res = _gdrive_json(*args)
    lst = res.get("files") or res if isinstance(res, dict) else res
    out = [x for x in lst if not x.get("trashed")]
    if folder_only:
        out = [x for x in out if x.get("mimeType") == "application/vnd.google-apps.folder"]
    return out


def push_notebook_to_drive(folder_name: str = "PawMusicModels") -> dict[str, Any]:
    colab_dir = ROOT / "colab"
    folders = _gdrive_find(folder_name, folder_only=True)
    if folders:
        root_id = folders[0]["id"]
    else:
        _gdrive_run("mutate", "mkdir", folder_name)
        folders = _gdrive_find(folder_name, folder_only=True)
        if not folders:
            raise RuntimeError(f"Created folder {folder_name} not visible in Drive search")
        root_id = folders[0]["id"]

    def ensure_sub(name: str, parent_id: str) -> str:
        found = _gdrive_find(name, parent_id=parent_id, folder_only=True)
        if found:
            return found[0]["id"]
        _gdrive_run("mutate", "mkdir", name, "--parent", parent_id)
        found = _gdrive_find(name, parent_id=parent_id, folder_only=True)
        if not found:
            raise RuntimeError(f"Created subfolder {name} not visible in Drive search")
        return found[0]["id"]

    code_id = ensure_sub("worker_code", root_id)
    eng_id = ensure_sub("engines", code_id)

    def upsert(local_path: Path, parent_id: str, mime: str | None = None) -> str:
        found = _gdrive_find(local_path.name, parent_id=parent_id)
        if found:
            cmd = ["mutate", "update", found[0]["id"], str(local_path)]
        else:
            cmd = ["mutate", "upload", str(local_path), "--parent", parent_id]
        if mime:
            cmd.extend(["--mime-type", mime])
        _gdrive_run(*cmd)
        if found:
            return found[0]["id"]
        refetched = _gdrive_find(local_path.name, parent_id=parent_id)
        if not refetched:
            raise RuntimeError(f"Uploaded file {local_path.name} not visible in Drive search")
        return refetched[0]["id"]

    notebook_id = upsert(
        colab_dir / "pawmusic_worker.ipynb", root_id, mime="application/vnd.google.colaboratory"
    )
    uploaded = {
        "notebook_id": notebook_id,
        "colab_url": f"https://colab.research.google.com/drive/{notebook_id}",
        "server_id": upsert(colab_dir / "worker_server.py", code_id),
        "engines": [
            upsert(p, eng_id) for p in sorted((colab_dir / "engines").glob("*.py"))
        ],
    }
    return uploaded


def _run_colab(
    colab_bin: str,
    *args: str,
    check: bool = True,
    input_text: str | None = None,
    timeout: float | None = None,
) -> sp.CompletedProcess[str]:
    cp = run_child(
        [colab_bin, *args],
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if check and cp.returncode != 0:
        msg = (cp.stderr or cp.stdout).strip()
        raise RuntimeError(f"{colab_bin} {' '.join(args)} failed: {msg}")
    return cp


def _ensure_colab_ssh_key() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "pawmusic"
    base.mkdir(parents=True, exist_ok=True)
    key_path = base / "colab_id_ed25519"
    if not key_path.is_file():
        run_child(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(key_path), "-C", "pawmusic-colab"],
            check=True,
            capture_output=True,
            text=True,
        )
    return key_path


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _close_tunnel(proc: sp.Popen) -> None:
    # Never signal a PID loaded from disk: it may have been reused.
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except sp.TimeoutExpired:
            proc.kill()
            proc.wait()


def _start_ssh_tunnel(
    colab_bin: str,
    session: str,
    key_path: Path,
    local_port: int,
    remote_port: int = 8765,
    log_path: Path | None = None,
) -> int:
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", session):
        raise ValueError("Invalid Colab session name")
    colab_exe = (shutil.which(colab_bin) or colab_bin).replace("\\", "/")
    null_hosts = "NUL" if os.name == "nt" else "/dev/null"
    proxy_cmd = f'"{colab_exe}" ssh --proxy-mode --force -s {session} -i "{key_path.as_posix()}"'
    ssh_cmd = [
        "ssh",
        "-N",
        "-L",
        f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
        "-i",
        str(key_path),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={null_hosts}",
        "-o",
        "BatchMode=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        f"ProxyCommand={proxy_cmd}",
        "root@colab",
    ]
    log_file = log_path or (ROOT / "work/ssh_tunnel.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {"stdin": sp.DEVNULL}
    if os.name == "nt":
        kwargs["creationflags"] = sp.DETACHED_PROCESS | sp.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True

    fh = log_file.open("w", encoding="utf-8")
    try:
        proc = open_child(ssh_cmd, stdout=fh, stderr=sp.STDOUT, **kwargs)
    finally:
        fh.close()

    atexit.register(_close_tunnel, proc)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 30.0
    last_probe_err: str | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_file.read_text(encoding="utf-8", errors="replace")[-1200:] if log_file.is_file() else ""
            raise RuntimeError(f"SSH tunnel exited with code {proc.returncode}:\n{tail}")
        try:
            with opener.open(f"http://127.0.0.1:{local_port}/ping", timeout=2) as resp:
                if resp.status == 200:
                    return int(proc.pid)
        except (OSError, urllib.error.URLError) as exc:
            last_probe_err = str(exc)
        time.sleep(0.4)

    _close_tunnel(proc)
    tail = log_file.read_text(encoding="utf-8", errors="replace")[-1200:] if log_file.is_file() else ""
    extra = f" (last probe error: {last_probe_err})" if last_probe_err else ""
    raise TimeoutError(f"Timed out waiting for SSH tunnel on 127.0.0.1:{local_port}{extra}:\n{tail}")


def start_colab_session(
    session: str = "pawmusic",
    gpu: str = "auto",
    policy: str = "commercial",
    colab_bin: str = "colab",
    state_file: Path | None = None,
) -> dict[str, Any]:
    """Allocate (or reuse) a Colab GPU VM via google-colab-cli, upload worker code, bootstrap & verify /health."""
    local_state = Path(state_file or os.environ.get("PAWMUSIC_WORKER_STATE") or DEFAULT_LOCAL_STATE)
    local_state.parent.mkdir(parents=True, exist_ok=True)

    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", session):
        raise ValueError("Invalid Colab session name")
    if local_state.is_file():
        old = json.loads(local_state.read_text(encoding="utf-8"))
        if old.get("status") != "stopped" and old.get("session") not in (None, session):
            raise ValueError("State belongs to another session; stop it first or use a separate state file")

    chosen_gpu = gpu.upper() if gpu.lower() != "auto" else "T4"
    sessions_cp = _run_colab(colab_bin, "sessions", check=False, timeout=20)
    sessions_cp.check_returncode()
    already_active = False
    for line in (sessions_cp.stdout or "").splitlines():
        if session in line.replace("│", " ").replace("|", " ").split() and not line.strip().startswith("[?]"):
            already_active = True
            for g in ("H100", "A100", "L4", "G4", "T4"):
                if g in line.upper():
                    chosen_gpu = g
                    break
            break

    if not already_active:
        gpu_candidates = ["L4", "A100", "T4"] if gpu.lower() == "auto" else [gpu.upper()]
        allocated = False
        last_err = ""
        for candidate in gpu_candidates:
            try:
                cp = _run_colab(colab_bin, "new", "-s", session, "--gpu", candidate, check=False, timeout=35)
                if cp.returncode == 0:
                    chosen_gpu = candidate
                    allocated = True
                    break
                last_err = (cp.stderr or cp.stdout).strip()
            except sp.TimeoutExpired:
                raise RuntimeError(f"Allocation of {session} uncertain; check colab sessions before retrying")
        if not allocated:
            raise RuntimeError(f"Failed to allocate Colab GPU ({gpu_candidates}): {last_err}")

    try:
        return _bootstrap_worker(colab_bin, session, policy, chosen_gpu, local_state)
    except BaseException:
        if not already_active:
            try:
                _run_colab(colab_bin, "stop", "-s", session, timeout=60)
            except (OSError, RuntimeError, sp.SubprocessError) as exc:
                raise RuntimeError(f"Bootstrap failed; VM {session} may still be billing. Check colab sessions.") from exc
        raise


def _bootstrap_worker(colab_bin: str, session: str, policy: str, chosen_gpu: str, local_state: Path) -> dict[str, Any]:
    colab_dir = ROOT / "colab"
    _run_colab(
        colab_bin,
        "exec",
        "-s",
        session,
        input_text="import os; os.makedirs('/content/paw_worker/engines', exist_ok=True)\n",
    )
    _run_colab(
        colab_bin,
        "upload",
        "-s",
        session,
        str(colab_dir / "worker_server.py"),
        "/content/paw_worker/worker_server.py",
    )
    for eng_file in sorted((colab_dir / "engines").glob("*.py")):
        _run_colab(
            colab_bin,
            "upload",
            "-s",
            session,
            str(eng_file),
            f"/content/paw_worker/engines/{eng_file.name}",
        )

    _run_colab(
        colab_bin,
        "exec",
        "-s",
        session,
        "--timeout",
        "0",
        "--env",
        f"PAWMUSIC_POLICY={policy}",
        "--env",
        "PAWMUSIC_TUNNEL=none",
        "-f",
        str(colab_dir / "bootstrap_remote.py"),
    )
    with tempfile.TemporaryDirectory(dir=local_state.parent) as tmp:
        pending = Path(tmp) / "worker_state.json"
        _run_colab(
            colab_bin,
            "download",
            "-s",
            session,
            "/content/worker_state.json",
            str(pending),
        )

        key_path = _ensure_colab_ssh_key()
        local_port = _pick_free_port()
        _start_ssh_tunnel(
            colab_bin,
            session,
            key_path,
            local_port,
            remote_port=8765,
            log_path=local_state.parent / "ssh_tunnel.log",
        )

        st = json.loads(pending.read_text(encoding="utf-8"))
        st["url"] = f"http://127.0.0.1:{local_port}"
        st["ssh_key"] = str(key_path)
        st["session"] = session
        st["colab_bin"] = colab_bin
        st["gpu_requested"] = chosen_gpu
        client = RemoteClient(st["url"], st["token"])
        health = client.health()
        pending.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8", newline="\n")
        pending.replace(local_state)
    return {
        **health,
        "session": session,
        "gpu_requested": chosen_gpu,
        "state_file": str(local_state),
    }


def stop_colab_session(
    args: argparse.Namespace,
) -> dict[str, Any]:
    local_state = args.state_file or Path(os.environ.get("PAWMUSIC_WORKER_STATE") or DEFAULT_LOCAL_STATE)
    given = getattr(args, "url", None) is not None or getattr(args, "token", None) is not None
    direct = given or bool(os.getenv("PAWMUSIC_REMOTE_URL") and os.getenv("PAWMUSIC_REMOTE_TOKEN"))
    if direct and (args.session or args.state_file):
        raise ValueError("Choose a direct worker or a Colab session, not both")
    managed = not direct and local_state.is_file()
    state = json.loads(local_state.read_text(encoding="utf-8")) if managed else {}
    if args.session and state.get("session") not in (None, args.session):
        raise ValueError("Requested session does not match the state file")
    session = args.session or state.get("session")
    colab_bin = args.colab_bin
    result: dict[str, Any] = {}
    if not session or (managed and state.get("session") and state.get("status") == "running"):
        try:
            result = _client_from_args(args).shutdown()
            time.sleep(0.5)
        except Exception as exc:
            result = {"worker_shutdown_note": str(exc)}

    worker_ok = result.get("status") == "shutting_down"
    vm_stopped = False
    if session and not args.keep_vm:
        try:
            cp = _run_colab(colab_bin, "stop", "-s", session, check=False, timeout=60)
            vm_stopped = cp.returncode == 0
            result["colab_stop_output"] = (cp.stdout or cp.stderr or "").strip()
        except (OSError, sp.SubprocessError) as exc:
            result["colab_stop_error"] = str(exc)
        status = "stopped" if vm_stopped else "stop_failed"
    elif worker_ok:
        status = "vm_kept" if session else "stopped"
    else:
        status = "stop_failed"

    if managed and (not session or state.get("session") == session):
        if worker_ok or vm_stopped:
            state.pop("token", None)
            state.pop("tunnel_pid", None)
        state["status"] = status
        local_state.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {**result, "session": session, "vm_stopped": vm_stopped, "stop_status": status}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PawMusic remote Colab GPU client")
    ap.add_argument("--state-file", type=Path)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("start")
    p.add_argument("--session", default="pawmusic")
    p.add_argument("--gpu", default="auto", help="auto (L4->A100->T4), L4, A100, T4, G4, H100")
    p.add_argument("--policy", default="commercial", choices=["commercial", "conditional", "all"])
    p.add_argument("--colab-bin", default="colab")

    sub.add_parser("status")
    sub.add_parser("models")

    p = sub.add_parser("stop")
    p.add_argument("--session")
    p.add_argument("--colab-bin", default="colab")
    p.add_argument("--keep-vm", action="store_true")

    for act in ("load", "unload"):
        p = sub.add_parser(act)
        p.add_argument("engine")

    p = sub.add_parser("lego")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--track", required=True)
    p.add_argument("--instrument", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--source-mix", type=Path)
    p.add_argument("--engine", default="acestep-1.5-xl-base")
    p.add_argument("--start-s", type=float, default=0.0)
    p.add_argument("--end-s", type=float, default=-1.0)
    p.add_argument("--bpm", type=float)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--gain-db", type=float, default=0.0)
    p.add_argument("--pan", type=float, default=0.0)

    p = sub.add_parser("repaint")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--track", required=True)
    p.add_argument("--start-s", type=float, required=True)
    p.add_argument("--end-s", type=float, required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--engine", default="acestep-1.5-xl-base")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50)

    p = sub.add_parser("generate")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--track", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--engine", default="acestep-1.5-xl-base")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--allow-conditional", action="store_true")
    p.add_argument("--allow-noncommercial", action="store_true")

    p = sub.add_parser("transcribe")
    p.add_argument("song_dir", type=Path)
    p.add_argument("input_audio", type=Path)
    p.add_argument("--track", required=True)
    p.add_argument("--engine", default="basic-pitch")
    p.add_argument("--synth", default="pluck")

    p = sub.add_parser("midi-gen")
    p.add_argument("song_dir", type=Path)
    p.add_argument("--track", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--engine", default="moonbeam")
    p.add_argument("--synth", default="pluck")
    p.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("push-notebook")
    p.add_argument("--folder", default="PawMusicModels")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "push-notebook":
        print(json.dumps(push_notebook_to_drive(args.folder), indent=2))
        return 0
    if args.cmd == "start":
        res = start_colab_session(
            session=args.session,
            gpu=args.gpu,
            policy=args.policy,
            colab_bin=args.colab_bin,
            state_file=args.state_file,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "stop":
        res = stop_colab_session(args)
        print(json.dumps(res, indent=2))
        return int(res["stop_status"] == "stop_failed")

    client = _client_from_args(args)
    if args.cmd == "status":
        print(json.dumps(client.health(), indent=2))
    elif args.cmd == "models":
        print(json.dumps(client.models(), indent=2))
    elif args.cmd == "load":
        print(json.dumps(client.load_engine(args.engine), indent=2))
    elif args.cmd == "unload":
        print(json.dumps(client.unload_engine(args.engine), indent=2))
    elif args.cmd == "lego":
        res = remote_lego(
            client,
            args.song_dir,
            args.track,
            args.instrument,
            args.prompt,
            source_mix=args.source_mix,
            engine=args.engine,
            start_s=args.start_s,
            end_s=args.end_s,
            bpm=args.bpm,
            seed=args.seed,
            steps=args.steps,
            gain_db=args.gain_db,
            pan=args.pan,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "repaint":
        res = remote_repaint(
            client,
            args.song_dir,
            args.track,
            args.start_s,
            args.end_s,
            args.prompt,
            engine=args.engine,
            seed=args.seed,
            steps=args.steps,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "generate":
        res = remote_generate(
            client,
            args.song_dir,
            args.track,
            args.prompt,
            duration=args.duration,
            engine=args.engine,
            seed=args.seed,
            steps=args.steps,
            allow_conditional=args.allow_conditional,
            allow_noncommercial=args.allow_noncommercial,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "transcribe":
        res = remote_transcribe(
            client, args.song_dir, args.input_audio, args.track, engine=args.engine, synth=args.synth
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "midi-gen":
        res = remote_midi_gen(
            client, args.song_dir, args.track, args.prompt, engine=args.engine, synth=args.synth, seed=args.seed
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
