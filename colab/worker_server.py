"""Persistent HTTP GPU worker server for PawMusic (Colab / remote / local test).

Uses Python stdlib ThreadingHTTPServer + a single serialized worker thread so
heavy GPU models never contend over VRAM, and holds sessions alive until an
authenticated POST /shutdown is issued.
"""

from __future__ import annotations

import argparse
import hmac
import importlib
import json
import os
import queue
import re
import secrets
import shutil
import subprocess as sp
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

COLAB_DIR = Path(__file__).resolve().parent
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

from engines.acestep import AceStepEngine
from engines.base import (
    EngineAdapter,
    VALID_POLICIES,
    check_license_policy,
    file_sha256,
    sync_weights,
    sync_weights_to_nvme,
)
from engines.basic_pitch_engine import BasicPitchEngine
from engines.midi_models import (
    AceMusicFlashEngine,
    MoonbeamEngine,
    NotaGenEngine,
    StableAudioOpenEngine,
    StubTestEngine,
    Yue2Engine,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _safe_filename(raw: str | None) -> str:
    if not raw:
        return "upload.bin"
    if ".." in raw or "/" in raw or "\\" in raw:
        raise ValueError(f"Unsafe upload filename: {raw!r}")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    if not cleaned:
        raise ValueError(f"Invalid upload filename: {raw!r}")
    return cleaned


def _probe_gpu() -> tuple[str, int, int]:
    if shutil.which("nvidia-smi") is None:
        return "cpu", 0, 0
    try:
        cp = sp.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if cp.returncode == 0 and cp.stdout.strip():
            line = cp.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                return parts[0], int(float(parts[1])), int(float(parts[2]))
    except (OSError, sp.SubprocessError, ValueError) as exc:
        sys.stderr.write(f"GPU probe unavailable (falling back to cpu): {exc}\n")
    return "cpu", 0, 0


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


class WorkerRuntime:
    def __init__(
        self,
        token: str,
        work_dir: Path,
        nvme_dir: Path,
        drive_dir: Path | None,
        policy: str,
        enable_test_engine: bool = False,
        state_file: Path | None = None,
        colab_unassign: bool = False,
    ) -> None:
        self.token = token
        self.work_dir = Path(work_dir)
        self.uploads_dir = self.work_dir / "uploads"
        self.outputs_dir = self.work_dir / "outputs"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.nvme_dir = Path(nvme_dir)
        self.nvme_dir.mkdir(parents=True, exist_ok=True)
        self.drive_dir = Path(drive_dir) if drive_dir else None
        self.policy = policy
        self.state_file = Path(state_file) if state_file else None
        self.colab_unassign = colab_unassign
        self.session_id = uuid.uuid4().hex[:12]
        self.started_at = time.monotonic()
        self.state_payload: dict[str, Any] = {}

        self._lock = threading.Lock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._uploads: dict[str, dict[str, Any]] = {}
        self._jobs: dict[str, dict[str, Any]] = {}
        self._artifacts: dict[str, dict[str, Any]] = {}
        self._requests: dict[str, str] = {}  # the client's request number -> job
        self._stop_event = threading.Event()
        self.server: ThreadingHTTPServer | None = None

        gpu_name, _, _ = _probe_gpu()
        self._device = "cuda" if gpu_name != "cpu" else "cpu"

        adapters: list[EngineAdapter] = [
            AceStepEngine("acestep-1.5-xl-base"),
            AceStepEngine("acestep-1.5-base"),
            BasicPitchEngine(),
            MoonbeamEngine(),
            NotaGenEngine(),
            AceMusicFlashEngine(),
            StableAudioOpenEngine(),
            Yue2Engine(),
        ]
        if enable_test_engine:
            adapters.append(StubTestEngine())
        self.engines: dict[str, EngineAdapter] = {a.spec.name: a for a in adapters}

        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def check_auth(self, header: str | None) -> bool:
        if not header or not header.startswith("Bearer "):
            return False
        given = header[len("Bearer ") :].strip()
        return hmac.compare_digest(given, self.token)

    def write_running_state(self, url: str) -> None:
        gpu_name, v_tot, _ = _probe_gpu()
        self.state_payload = {
            "status": "running",
            "session_id": self.session_id,
            "url": url,
            "token": self.token,
            "gpu": gpu_name,
            "vram_total_mb": v_tot,
            "policy": self.policy,
            "loaded_engines": self.loaded_engines(),
            "started_at": _now_iso(),
        }
        if self.state_file:
            _write_json_atomic(self.state_file, self.state_payload)

    def loaded_engines(self) -> list[str]:
        with self._lock:
            return [name for name, eng in self.engines.items() if eng.is_loaded]

    def _persist_weights_to_drive(self) -> None:
        if self.drive_dir:
            sync_weights(self.nvme_dir, self.drive_dir)

    def load_engine(self, name: str) -> dict[str, Any]:
        if name not in self.engines:
            raise KeyError(f"Unknown engine '{name}'")
        eng = self.engines[name]
        if not eng.is_loaded:
            eng.load(self.nvme_dir, self._device)
            self._persist_weights_to_drive()
        return eng.spec.to_dict(loaded=eng.is_loaded)

    def unload_engine(self, name: str) -> dict[str, Any]:
        if name not in self.engines:
            raise KeyError(f"Unknown engine '{name}'")
        eng = self.engines[name]
        if eng.is_loaded:
            eng.unload()
        return eng.spec.to_dict(loaded=eng.is_loaded)

    def health(self) -> dict[str, Any]:
        gpu_name, v_tot, v_free = _probe_gpu()
        return {
            "status": "running",
            "session_id": self.session_id,
            "gpu": gpu_name,
            "vram_total_mb": v_tot,
            "vram_free_mb": v_free,
            "loaded_engines": self.loaded_engines(),
            "queue_depth": self._queue.qsize(),
            "uptime_s": round(time.monotonic() - self.started_at, 2),
            "policy": self.policy,
        }

    def models_list(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "models": [eng.spec.to_dict(loaded=eng.is_loaded) for eng in self.engines.values()],
        }

    def save_upload(self, raw_filename: str | None, data: bytes) -> dict[str, Any]:
        fname = _safe_filename(raw_filename)
        uid = uuid.uuid4().hex[:12]
        dst = self.uploads_dir / f"{uid}_{fname}"
        dst.write_bytes(data)
        rec = {
            "upload_id": uid,
            "filename": fname,
            "path": str(dst),
            "bytes": len(data),
            "sha256": file_sha256(dst),
        }
        with self._lock:
            self._uploads[uid] = rec
        return {k: v for k, v in rec.items() if k != "path"}

    def submit_job(self, body: dict[str, Any]) -> dict[str, Any]:
        role = str(body.get("role", "")).strip()
        engine_name = str(body.get("engine", "")).strip()
        if engine_name not in self.engines:
            raise KeyError(f"Unknown engine '{engine_name}'")
        eng = self.engines[engine_name]
        if role not in eng.spec.roles:
            raise ValueError(f"Engine '{engine_name}' does not support role '{role}' (supports {eng.spec.roles})")

        check_license_policy(
            eng.spec,
            policy=self.policy,
            allow_conditional=bool(body.get("allow_conditional", False)),
            allow_noncommercial=bool(body.get("allow_noncommercial", False)),
        )

        # A client that lost the answer asks again with the same number and gets the job it already has.
        request_id = str(body.get("request_id") or "")
        with self._lock:
            if request_id in self._requests:
                return self._public_job(self._jobs[self._requests[request_id]])

        upload_ids = list(body.get("upload_ids") or [])
        upload_paths: list[Path] = []
        with self._lock:
            for uid in upload_ids:
                if uid not in self._uploads:
                    raise KeyError(f"Unknown upload_id '{uid}'")
                upload_paths.append(Path(self._uploads[uid]["path"]))

        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "status": "queued",
            "role": role,
            "engine": engine_name,
            "license": eng.spec.license,
            "commercial_ok": eng.spec.commercial_ok,
            "params": dict(body.get("params") or {}),
            "upload_paths": [str(p) for p in upload_paths],
            "created_at": _now_iso(),
            "finished_at": None,
            "error": None,
            "artifacts": [],
        }
        with self._lock:
            if request_id:
                if request_id in self._requests:
                    return self._public_job(self._jobs[self._requests[request_id]])
                self._requests[request_id] = job_id
            self._jobs[job_id] = job
        self._queue.put(job_id)
        return self._public_job(job)

    def _public_job(self, job: dict[str, Any]) -> dict[str, Any]:
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "role": job["role"],
            "engine": job["engine"],
            "license": job["license"],
            "commercial_ok": job["commercial_ok"],
            "created_at": job["created_at"],
            "finished_at": job["finished_at"],
            "error": job["error"],
            "artifacts": job["artifacts"],
        }

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Unknown job_id '{job_id}'")
            return self._public_job(self._jobs[job_id])

    def get_artifact(self, artifact_id: str) -> dict[str, Any]:
        with self._lock:
            if artifact_id not in self._artifacts:
                raise KeyError(f"Unknown artifact_id '{artifact_id}'")
            return dict(self._artifacts[artifact_id])

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if job_id is None:
                break
            with self._lock:
                job = self._jobs[job_id]
                job["status"] = "running"
            try:
                eng = self.engines[job["engine"]]
                if not eng.is_loaded:
                    eng.load(self.nvme_dir, self._device)
                    self._persist_weights_to_drive()
                out_dir = self.outputs_dir / job_id
                raw_artifacts = eng.run(
                    job["role"],
                    job["params"],
                    [Path(p) for p in job["upload_paths"]],
                    out_dir,
                )
                art_records: list[dict[str, Any]] = []
                for art in raw_artifacts:
                    p = Path(art["path"])
                    aid = uuid.uuid4().hex[:12]
                    digest = file_sha256(p)
                    rec = {
                        "artifact_id": aid,
                        "filename": p.name,
                        "kind": art.get("kind", "binary"),
                        "bytes": p.stat().st_size,
                        "sha256": digest,
                        "metadata": art.get("metadata") or {},
                    }
                    with self._lock:
                        self._artifacts[aid] = {**rec, "path": str(p)}
                    art_records.append(rec)
                with self._lock:
                    job["artifacts"] = art_records
                    job["status"] = "succeeded"
                    job["finished_at"] = _now_iso()
            except Exception as exc:
                with self._lock:
                    job["status"] = "failed"
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["finished_at"] = _now_iso()

    def request_shutdown(self) -> None:
        def _stop() -> None:
            time.sleep(0.05)
            self._stop_event.set()
            self._queue.put(None)
            for eng in self.engines.values():
                try:
                    if eng.is_loaded:
                        eng.unload()
                except Exception as exc:
                    sys.stderr.write(f"Warning: failed unloading engine on shutdown: {exc}\n")
            try:
                self._persist_weights_to_drive()
            except OSError as exc:
                sys.stderr.write(f"Warning: failed persisting weights on shutdown: {exc}\n")
            if self.state_file:
                stopped = {
                    k: v
                    for k, v in self.state_payload.items()
                    if k != "token"
                }
                stopped["status"] = "stopped"
                stopped["stopped_at"] = _now_iso()
                _write_json_atomic(self.state_file, stopped)
            if self.server is not None:
                self.server.shutdown()
            if self.colab_unassign:
                try:
                    colab_runtime = importlib.import_module("google.colab.runtime")
                    colab_runtime.unassign()
                except Exception as exc:
                    sys.stderr.write(f"Warning: Colab runtime.unassign() failed: {exc}\n")

        threading.Thread(target=_stop, daemon=True).start()


def make_handler(rt: WorkerRuntime) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Any) -> None:
            body = (json.dumps(payload) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            return self.rfile.read(length) if length > 0 else b""

        def _require_auth(self) -> bool:
            if rt.check_auth(self.headers.get("Authorization")):
                return True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
            return False

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/ping":
                self._send_json(HTTPStatus.OK, {"ok": True})
                return
            if not self._require_auth():
                return
            if path == "/health":
                self._send_json(HTTPStatus.OK, rt.health())
            elif path == "/models":
                self._send_json(HTTPStatus.OK, rt.models_list())
            elif path.startswith("/jobs/"):
                job_id = path[len("/jobs/") :]
                try:
                    self._send_json(HTTPStatus.OK, rt.get_job(job_id))
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            elif path.startswith("/artifacts/"):
                aid = path[len("/artifacts/") :]
                try:
                    rec = rt.get_artifact(aid)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                p = Path(rec["path"])
                data = p.read_bytes()
                ctype = (
                    "audio/wav"
                    if p.suffix.lower() == ".wav"
                    else ("audio/midi" if p.suffix.lower() in (".mid", ".midi") else "application/octet-stream")
                )
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-SHA256", rec["sha256"])
                self.send_header("X-Filename", rec["filename"])
                self.end_headers()
                self.wfile.write(data)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if not self._require_auth():
                return
            if path == "/uploads":
                raw = self._read_body()
                try:
                    rec = rt.save_upload(self.headers.get("X-Filename"), raw)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.CREATED, rec)
                return

            raw = self._read_body()
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            if path == "/models/load":
                try:
                    self._send_json(HTTPStatus.OK, rt.load_engine(str(body.get("engine", ""))))
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            elif path == "/models/unload":
                try:
                    self._send_json(HTTPStatus.OK, rt.unload_engine(str(body.get("engine", ""))))
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            elif path == "/jobs":
                try:
                    job = rt.submit_job(body)
                    self._send_json(HTTPStatus.ACCEPTED, job)
                except PermissionError as exc:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            elif path == "/shutdown":
                self._send_json(HTTPStatus.OK, {"status": "shutting_down"})
                rt.request_shutdown()
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route {path}"})

    return Handler


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PawMusic persistent GPU worker server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token-stdin", action="store_true", help="Read one credential line from stdin instead of generating it")
    ap.add_argument("--state-file", type=Path)
    ap.add_argument("--public-url")
    ap.add_argument("--work-dir", type=Path, default=Path(tempfile.gettempdir()) / "pawmusic_worker")
    ap.add_argument("--drive-dir", type=Path)
    ap.add_argument("--nvme-dir", type=Path, default=Path(tempfile.gettempdir()) / "pawmusic_cache")
    ap.add_argument("--policy", default="commercial", choices=VALID_POLICIES)
    ap.add_argument("--preload", default="")
    ap.add_argument("--enable-test-engine", action="store_true")
    ap.add_argument("--colab-unassign", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    token = sys.stdin.readline().strip() if args.token_stdin else secrets.token_urlsafe(32)
    if not token:
        ap.error("Missing worker credential on stdin")
    if args.drive_dir:
        sync_weights_to_nvme(args.drive_dir, args.nvme_dir)

    rt = WorkerRuntime(
        token=token,
        work_dir=args.work_dir,
        nvme_dir=args.nvme_dir,
        drive_dir=args.drive_dir,
        policy=args.policy,
        enable_test_engine=args.enable_test_engine,
        state_file=args.state_file,
        colab_unassign=args.colab_unassign,
    )
    for name in [x.strip() for x in args.preload.split(",") if x.strip()]:
        rt.load_engine(name)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(rt))
    rt.server = server
    actual_port = server.server_address[1]
    url = args.public_url or f"http://{args.host}:{actual_port}"
    rt.write_running_state(url)
    print(f"PawMusic worker listening on {url} (policy={args.policy})", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
