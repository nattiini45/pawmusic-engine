"""End-to-end verification suite for colab worker server, remote client, adapters, and notebook."""

from __future__ import annotations

import ast
import json
import subprocess as sp
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
sys.path.insert(0, str(ROOT / "colab"))

import daw
import midi_ops
import project
import remote
from engines.acestep import AceStepEngine, build_generation_payload, resolve_pre_ampere_dtype
from engines.base import ACESTEP_TRACK_CLASSES
from engines.basic_pitch_engine import BasicPitchEngine
from engines.midi_models import MoonbeamEngine, NotaGenEngine, Yue2Engine


def _expect_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"Expected {exc_type.__name__}, but call succeeded")


# 1. Validate Colab notebook structure & Python syntax of every code cell + bootstrap_remote.py
nb_path = ROOT / "colab/pawmusic_worker.ipynb"
nb = json.loads(nb_path.read_text(encoding="utf-8"))
assert nb["nbformat"] == 4
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
assert len(code_cells) >= 4
for idx, cell in enumerate(code_cells):
    src = "".join(cell["source"])
    ast.parse(src, filename=f"pawmusic_worker.ipynb:cell_{idx}")

bootstrap_path = ROOT / "colab/bootstrap_remote.py"
ast.parse(bootstrap_path.read_text(encoding="utf-8"), filename=str(bootstrap_path))
for source in [bootstrap_path.read_text(encoding="utf-8"), *("".join(c["source"]) for c in code_cells)]:
    assert not any(isinstance(n, ast.Constant) and n.value == "--token" for n in ast.walk(ast.parse(source)))

# Verify CLI parser supports headless start/stop flags
assert "--token" not in remote.build_parser().format_help()
p_args = remote.build_parser().parse_args(["start", "--session", "s1", "--gpu", "A100", "--policy", "commercial"])
assert p_args.cmd == "start" and p_args.session == "s1" and p_args.gpu == "A100"
p_stop = remote.build_parser().parse_args(["stop", "--session", "s1", "--keep-vm"])
assert p_stop.cmd == "stop" and p_stop.session == "s1" and p_stop.keep_vm is True

# 2. Validate adapter imports without torch + ACE-Step payload contracts
assert len(ACESTEP_TRACK_CLASSES) == 12
xl = AceStepEngine("acestep-1.5-xl-base")
base2b = AceStepEngine("acestep-1.5-base")
assert xl.spec.commercial_ok == "yes" and base2b.spec.commercial_ok == "yes"
assert BasicPitchEngine().spec.commercial_ok == "yes"
assert MoonbeamEngine().spec.commercial_ok == "yes"
assert NotaGenEngine().spec.commercial_ok == "yes"
assert Yue2Engine().spec.commercial_ok == "no"

p_lego = build_generation_payload("lego", {"track_name": "drums", "prompt": "punchy kit", "bpm": 128}, Path("mix.wav"))
assert p_lego["task_type"] == "lego" and p_lego["audio_format"] == "wav" and p_lego["track_name"] == "drums"
assert p_lego["instruction"] == "Generate the DRUMS track based on the audio context:"
assert p_lego["chunk_mask_mode"] == "auto"
p_repaint = build_generation_payload("repaint", {"start_s": 2.0, "end_s": 4.0, "prompt": "tom fill"}, Path("mix.wav"))
assert p_repaint["task_type"] == "repaint" and p_repaint["chunk_mask_mode"] == "explicit"
assert p_repaint["instruction"] == "Repaint the mask area based on the given conditions:"
assert resolve_pre_ampere_dtype("acestep-1.5-base", {}) == "float32"
assert resolve_pre_ampere_dtype("acestep-1.5-xl-base", {}) == "float16"
assert resolve_pre_ampere_dtype("acestep-1.5-base", {"ACESTEP_DTYPE": "float16"}) == "float16"
_expect_raises(ValueError, build_generation_payload, "lego", {"track_name": "theremin"}, Path("mix.wav"))
_expect_raises(ValueError, build_generation_payload, "repaint", {"start_s": 10.0, "end_s": 5.0}, Path("mix.wav"))

# 3. Real worker_server.py subprocess + RemoteClient E2E
with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    state_file = tmp_path / "worker_state.json"
    work_dir = tmp_path / "worker_work"
    drive_dir = tmp_path / "worker_drive"
    nvme_dir = tmp_path / "worker_nvme"
    (drive_dir / "acestep").mkdir(parents=True, exist_ok=True)
    (drive_dir / "acestep/cached.bin").write_bytes(b"cached-weights-v1")
    token = "dummy-credential-for-isolated-loopback-only"

    proc = sp.Popen(
        [
            sys.executable,
            "-B",
            str(ROOT / "colab/worker_server.py"),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--token-stdin",
            "--state-file",
            str(state_file),
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--nvme-dir",
            str(nvme_dir),
            "--policy",
            "commercial",
            "--enable-test-engine",
        ],
        stdin=sp.PIPE,
        stdout=sp.PIPE,
        stderr=sp.STDOUT,
        text=True,
    )
    try:
        assert token not in proc.args
        proc.stdin.write(token + "\n")
        proc.stdin.close()
        # Wait for state file to appear
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and not state_file.is_file():
            if proc.poll() is not None:
                raise RuntimeError(f"worker exited early:\n{proc.stdout.read() if proc.stdout else ''}")
            time.sleep(0.1)
        assert state_file.is_file(), "Timed out waiting for worker_state.json"

        # Auto-discover via state_file & verify Drive -> NVMe warm sync
        assert (nvme_dir / "acestep/cached.bin").read_bytes() == b"cached-weights-v1"
        url, disc_tok = remote.discover_worker(state_file=state_file)
        assert disc_tok == token
        no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with no_proxy.open(f"{url}/ping", timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True

        # Planted auth failure: wrong token -> 401
        bad_client = remote.RemoteClient(url, "wrong-token")
        err_auth = _expect_raises(PermissionError, bad_client.health)
        assert "401" in str(err_auth)

        client = remote.RemoteClient(url, token)
        health = client.health()
        assert health["status"] == "running" and health["policy"] == "commercial"
        models = client.models()["models"]
        assert any(m["name"] == "acestep-1.5-xl-base" for m in models)

        # Planted license failures: YuE2 (CC BY-NC) & ACE Flash (conditional) blocked under commercial policy
        err_nc = _expect_raises(PermissionError, client.run_job, "generate", "yue2-3b", {"prompt": "test"})
        assert "403" in str(err_nc)
        err_cond = _expect_raises(PermissionError, client.run_job, "generate", "ace-music-v1-flash", {"prompt": "test"})
        assert "403" in str(err_cond)
        # Explicit allow_conditional=True passes the 403 policy gate (fails downstream only because CLI isn't configured)
        err_optin = _expect_raises(
            RuntimeError,
            client.run_job,
            "generate",
            "ace-music-v1-flash",
            {"prompt": "test"},
            allow_conditional=True,
        )
        assert "PAWMUSIC_ACE_FLASH_CMD" in str(err_optin)

        # Song E2E workflow
        song_dir = tmp_path / "ColabSong"
        project.init_song(song_dir, name="Colab Song", bpm=120.0, key="Dm", bars=2)
        midi_ops.from_json(
            {"bpm": 120, "notes": [{"beat": 0.0, "dur": 1.5, "pitch": 62, "vel": 95}, {"beat": 2.0, "dur": 1.5, "pitch": 65, "vel": 95}]},
            song_dir / "midi/lead.mid",
        )
        project.add_track(song_dir, "lead", "midi", "midi/lead.mid", engine={"type": "synth", "name": "pluck"})

        # Lego: bounces mix -> uploads -> downloads isolated stem WAV
        res_lego = remote.remote_lego(
            client,
            song_dir,
            track_id="live_drums",
            instrument="drums",
            prompt="tight indie drum groove",
            engine="test-stub",
        )
        stem_path = song_dir / "stems/live_drums.wav"
        assert stem_path.is_file()
        assert res_lego["track"]["provenance"]["role"] == "lego"
        before_audio, sr = sf.read(str(stem_path), dtype="float32")
        assert sr == 48000 and len(before_audio) > 48000 * 4

        # Repaint: preserves outside window [1.0, 2.0] bit-identically!
        remote.remote_repaint(
            client,
            song_dir,
            track_id="live_drums",
            start_s=1.0,
            end_s=2.0,
            prompt="snare fill",
            engine="test-stub",
        )
        after_audio, _ = sf.read(str(stem_path), dtype="float32")
        assert np.array_equal(before_audio[: 48000], after_audio[: 48000])
        assert not np.array_equal(before_audio[48000:96000], after_audio[48000:96000])
        assert np.array_equal(before_audio[96000:], after_audio[96000:])

        # Planted failure: lock stem -> repaint MUST refuse locally BEFORE upload
        project.lock_track(song_dir, "live_drums")
        _expect_raises(
            PermissionError,
            remote.remote_repaint,
            client,
            song_dir,
            "live_drums",
            0.5,
            1.0,
            "nope",
            engine="test-stub",
        )

        # Transcribe & MIDI-gen
        res_tr = remote.remote_transcribe(client, song_dir, stem_path, track_id="hum_mid", engine="test-stub")
        assert (song_dir / "midi/hum_mid.mid").is_file() and res_tr["track"]["kind"] == "midi"

        res_mg = remote.remote_midi_gen(client, song_dir, track_id="keys_mid", prompt="warm Rhodes chords", engine="test-stub")
        assert (song_dir / "midi/keys_mid.mid").is_file()
        assert midi_ops.inspect_midi(song_dir / "midi/keys_mid.mid")["note_count"] == 8

        # Final DAW bounce of hybrid MIDI + lego/repainted stems
        receipt = daw.render_song(song_dir, tag="hybrid_final")
        assert Path(receipt["master_flac"]).is_file()
        assert set(receipt["track_stats"]) == {"lead", "live_drums", "hum_mid", "keys_mid"}

        # Simulate newly downloaded weights on NVMe and verify shutdown persists them back to Drive
        (nvme_dir / "acestep").mkdir(parents=True, exist_ok=True)
        (nvme_dir / "acestep/new_ckpt.bin").write_bytes(b"fresh-ckpt-v2")

        # Explicit shutdown via CLI -> updates state_file to stopped and removes token
        cp_stop = sp.run(
            [sys.executable, "-B", str(ROOT / "Tools/paw.py"), "remote", "--state-file", str(state_file), "stop"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "shutting_down" in cp_stop.stdout
        proc.wait(timeout=10)
        assert proc.returncode == 0
        assert token not in proc.stdout.read()
        stopped_state = json.loads(state_file.read_text(encoding="utf-8"))
        assert stopped_state["status"] == "stopped" and "token" not in stopped_state
        assert (drive_dir / "acestep/new_ckpt.bin").read_bytes() == b"fresh-ckpt-v2"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

print("PASS remote")
