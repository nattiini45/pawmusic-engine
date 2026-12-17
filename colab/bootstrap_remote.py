"""Headless Colab bootstrap script executed via `colab exec -f colab/bootstrap_remote.py`."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess as sp
import time
import urllib.error
import urllib.request
from pathlib import Path

PORT = int(os.environ.get("PAWMUSIC_PORT", "8765"))
POLICY = os.environ.get("PAWMUSIC_POLICY", "commercial")
STATE_FILE = Path(os.environ.get("PAWMUSIC_STATE_FILE", "/content/worker_state.json"))
WORKER_CODE = Path(os.environ.get("PAWMUSIC_WORKER_CODE", "/content/paw_worker"))
NVME_CACHE = Path("/content/paw_cache")
CLOUDFLARED_BIN = Path("/content/cloudflared")
CLOUDFLARED_LOG = Path("/content/cloudflared.log")
WORKER_LOG = Path("/content/pawmusic_worker.log")
BP_VENV = Path("/content/bp_venv")

drive_mounted = Path("/content/drive/MyDrive").is_dir()
DRIVE_ROOT = Path("/content/drive/MyDrive/PawMusicModels") if drive_mounted else None
DRIVE_WEIGHTS = (DRIVE_ROOT / "weights") if DRIVE_ROOT else None
UV_CACHE_DIR = (DRIVE_ROOT / "uv_cache") if DRIVE_ROOT else Path("/content/uv_cache")

for p in (NVME_CACHE, UV_CACHE_DIR, WORKER_CODE):
    p.mkdir(parents=True, exist_ok=True)
if DRIVE_WEIGHTS:
    DRIVE_WEIGHTS.mkdir(parents=True, exist_ok=True)

os.environ["UV_CACHE_DIR"] = str(UV_CACHE_DIR)
os.environ["HF_HOME"] = str(NVME_CACHE / "huggingface")
os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(NVME_CACHE / "acestep" / "checkpoints")

UV_BIN = shutil.which("uv") or "/usr/local/bin/uv"
if not Path(UV_BIN).is_file():
    raise RuntimeError(f"uv binary not found at {UV_BIN}")

# 1. ACE-Step 1.5 requires Python >=3.11,<3.13 (Colab system Python is 3.13)
acestep_repo = (DRIVE_ROOT / "ACE-Step-1.5") if DRIVE_ROOT else Path("/content/ACE-Step-1.5")
if not acestep_repo.exists():
    sp.run(
        ["git", "clone", "--depth", "1", "https://github.com/ACE-Step/ACE-Step-1.5.git", str(acestep_repo)],
        check=True,
    )

acestep_py = acestep_repo / ".venv/bin/python"
if not acestep_py.is_file():
    sp.run([UV_BIN, "sync", "--python", "3.11"], cwd=str(acestep_repo), check=True)
sp.run([UV_BIN, "pip", "install", "--python", str(acestep_py), "-q", "huggingface_hub"], check=True)

# 2. Dedicated Python 3.11 venv for Spotify Basic Pitch (pin numpy<2 and setuptools<81 for resampy/pkg_resources)
bp_py = BP_VENV / "bin/python"
if not bp_py.is_file() or sp.run([str(bp_py), "-c", "from basic_pitch.inference import Model, predict"], capture_output=True).returncode != 0:
    sp.run([UV_BIN, "venv", "--clear", "--python", "3.11", str(BP_VENV)], check=True)
    sp.run([UV_BIN, "pip", "install", "--python", str(bp_py), "-q", "basic-pitch[onnx]", "numpy<2", "setuptools<81"], check=True)

# 3. Stop any prior tunnel or worker on this VM before launching fresh instances
sp.run(["pkill", "-f", "/content/cloudflared"], check=False)
sp.run(["pkill", "-f", "worker_server.py"], check=False)
time.sleep(0.5)

if CLOUDFLARED_LOG.exists():
    CLOUDFLARED_LOG.unlink()
if STATE_FILE.exists():
    STATE_FILE.unlink()

if not (WORKER_CODE / "worker_server.py").is_file():
    raise FileNotFoundError(f"Missing {WORKER_CODE / 'worker_server.py'}; upload worker code first.")

tunnel_mode = os.environ.get("PAWMUSIC_TUNNEL", "none").strip().lower()
public_url = f"http://127.0.0.1:{PORT}"

if tunnel_mode == "cloudflared":
    if not CLOUDFLARED_BIN.is_file():
        cached_cf = (DRIVE_ROOT / "bin/cloudflared") if DRIVE_ROOT else None
        if cached_cf and cached_cf.is_file():
            shutil.copy2(cached_cf, CLOUDFLARED_BIN)
        else:
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
            urllib.request.urlretrieve(url, str(CLOUDFLARED_BIN))
            if cached_cf:
                cached_cf.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(CLOUDFLARED_BIN, cached_cf)
        CLOUDFLARED_BIN.chmod(0o755)

    cf_fh = CLOUDFLARED_LOG.open("w", encoding="utf-8")
    try:
        sp.Popen(
            [str(CLOUDFLARED_BIN), "tunnel", "--url", f"http://127.0.0.1:{PORT}"],
            stdin=sp.DEVNULL,
            stdout=cf_fh,
            stderr=sp.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    finally:
        cf_fh.close()

    public_url = ""
    pattern = re.compile(r"https://[A-Za-z0-9-]+\.trycloudflare\.com")
    deadline = time.monotonic() + 45.0
    while time.monotonic() < deadline:
        if CLOUDFLARED_LOG.is_file():
            text = CLOUDFLARED_LOG.read_text(encoding="utf-8", errors="replace")
            m = pattern.search(text)
            if m:
                public_url = m.group(0)
                break
        time.sleep(0.4)

    if not public_url:
        log_tail = CLOUDFLARED_LOG.read_text(encoding="utf-8", errors="replace")[-1000:] if CLOUDFLARED_LOG.is_file() else ""
        raise RuntimeError(f"Timed out waiting for cloudflared URL:\n{log_tail}")

bearer_token = secrets.token_urlsafe(32)
cmd = [
    str(acestep_py),
    "-u",
    str(WORKER_CODE / "worker_server.py"),
    "--host",
    "127.0.0.1",
    "--port",
    str(PORT),
    "--token",
    bearer_token,
    "--public-url",
    public_url,
    "--state-file",
    str(STATE_FILE),
    "--nvme-dir",
    str(NVME_CACHE),
    "--policy",
    POLICY,
]
if DRIVE_WEIGHTS:
    cmd.extend(["--drive-dir", str(DRIVE_WEIGHTS)])

worker_env = dict(os.environ)
worker_env["PAWMUSIC_BASIC_PITCH_PYTHON"] = str(bp_py)
worker_env["MPLBACKEND"] = "Agg"

wk_fh = WORKER_LOG.open("w", encoding="utf-8")
try:
    sp.Popen(
        cmd,
        stdin=sp.DEVNULL,
        stdout=wk_fh,
        stderr=sp.STDOUT,
        env=worker_env,
        start_new_session=True,
        close_fds=True,
    )
finally:
    wk_fh.close()

ready = False
deadline = time.monotonic() + 30.0
last_probe_err: str | None = None
while time.monotonic() < deadline:
    if STATE_FILE.is_file():
        try:
            st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if st.get("status") == "running":
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/ping", timeout=3) as resp:
                    if resp.status == 200:
                        ready = True
                        break
        except (OSError, json.JSONDecodeError, urllib.error.URLError, ValueError) as exc:
            last_probe_err = str(exc)
    time.sleep(0.4)

if not ready:
    w_tail = WORKER_LOG.read_text(encoding="utf-8", errors="replace")[-1500:] if WORKER_LOG.is_file() else ""
    extra = f" (last probe error: {last_probe_err})" if last_probe_err else ""
    raise RuntimeError(f"worker_server.py did not become ready{extra}:\n{w_tail}")

if DRIVE_ROOT:
    shutil.copy2(STATE_FILE, DRIVE_ROOT / "worker_state.json")

st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
summary = {
    "status": st["status"],
    "url": st["url"],
    "gpu": st.get("gpu"),
    "vram_total_mb": st.get("vram_total_mb"),
    "policy": st.get("policy"),
    "drive_mounted": drive_mounted,
    "state_file": str(STATE_FILE),
}
print("PAWMUSIC_BOOTSTRAP_OK " + json.dumps(summary))
