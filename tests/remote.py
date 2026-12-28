"""End-to-end verification suite for colab worker server, remote client, adapters, and notebook."""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import os
import subprocess as sp
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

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
        stem_path = song_dir / res_lego["track"]["source"]
        assert stem_path.is_file() and stem_path.parent == song_dir / "recordings"
        assert res_lego["track"]["provenance"]["role"] == "lego"
        before_audio, sr = sf.read(str(stem_path), dtype="float32")
        assert sr == 48000 and len(before_audio) > 48000 * 4

        # Repaint: preserves outside window [1.0, 2.0] bit-identically!
        repainted = remote.remote_repaint(
            client,
            song_dir,
            track_id="live_drums",
            start_s=1.0,
            end_s=2.0,
            prompt="snare fill",
            engine="test-stub",
        )
        painted_path = song_dir / repainted["track"]["source"]
        assert painted_path != stem_path and np.array_equal(sf.read(str(stem_path), dtype="float32")[0], before_audio)
        after_audio, _ = sf.read(str(painted_path), dtype="float32")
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

# 4. Which worker a client uses. Two loopback stand-ins play "the address that was given" and "another
# worker"; every child process (gdrive, ssh, colab) is recorded and none is started.
GIVEN, OTHER = "given-worker-credential", "other-worker-credential"


def _stand_in(seen: list) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append((self.path, self.headers.get("Authorization", "").removeprefix("Bearer ")))
            body = json.dumps({"status": "shutting_down" if self.path == "/shutdown" else "running"}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _answer

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


@contextlib.contextmanager
def _two_workers():
    given_seen, other_seen, children, tunnels = [], [], [], []
    given, given_url = _stand_in(given_seen)
    other, other_url = _stand_in(other_seen)

    def child(command, **kwargs):
        children.append(list(command))
        return sp.CompletedProcess(command, 0, "", "")

    try:
        with tempfile.TemporaryDirectory() as tmp:
            clean = {k: v for k, v in os.environ.items() if not k.startswith("PAWMUSIC_")}
            default = Path(tmp) / "default_state.json"
            with mock.patch.dict(os.environ, clean, clear=True), \
                    mock.patch.object(remote, "DEFAULT_LOCAL_STATE", default), \
                    mock.patch.object(remote, "run_child", child), \
                    mock.patch.object(remote, "open_child", lambda *a, **k: children.append(a[0])), \
                    mock.patch.object(remote, "_start_ssh_tunnel", lambda *a, **k: tunnels.append(a)), \
                    mock.patch.object(remote, "_pick_free_port", lambda: other.server_address[1]):
                yield argparse.Namespace(
                    tmp=Path(tmp), default=default, given_url=given_url, other_url=other_url,
                    given=given_seen, other=other_seen, children=children, tunnels=tunnels,
                )
    finally:
        for server in (given, other):
            server.shutdown()
            server.server_close()


def _write_state(path: Path, url: str, **extra) -> Path:
    path.write_text(json.dumps({"status": "running", "url": url, "token": OTHER, **extra}), encoding="utf-8")
    return path


def _colab_state(path: Path, url: str) -> Path:
    key = path.with_name("ssh_key")
    key.write_text("not a real key", encoding="utf-8")
    return _write_state(path, url, session="pawmusic", ssh_key=str(key), colab_bin="colab")


def _uses_the_given_address(w, state_file: Path | None = None) -> None:
    args = argparse.Namespace(url=w.given_url, token=GIVEN, state_file=state_file)
    remote._client_from_args(args).health()
    assert w.given == [("/health", GIVEN)], f"given worker got {w.given}"
    assert not w.other and not w.tunnels and not w.children, (w.other, w.tunnels, w.children)


def given_address_over_environment(w) -> None:
    os.environ.update(PAWMUSIC_REMOTE_URL=w.other_url, PAWMUSIC_REMOTE_TOKEN=OTHER)
    _uses_the_given_address(w)


def given_address_over_state_files(w) -> None:
    state = _write_state(w.tmp / "worker_state.json", w.other_url)
    os.environ["PAWMUSIC_WORKER_STATE"] = str(state)
    _write_state(w.default, w.other_url)
    _uses_the_given_address(w, state)


def given_address_over_running_colab_session(w) -> None:
    _uses_the_given_address(w, _colab_state(w.default, w.other_url))


def given_address_never_searches_drive(w) -> None:
    _uses_the_given_address(w)


def _refuses_half_an_address(w, **given) -> None:
    os.environ.update(PAWMUSIC_REMOTE_URL=w.other_url, PAWMUSIC_REMOTE_TOKEN=OTHER)
    state = _colab_state(w.default, w.other_url)
    args = argparse.Namespace(**{"url": None, "token": None, "state_file": state, **given})
    for call in (lambda: remote._client_from_args(args).health(), lambda: remote.discover_worker(**vars(args))):
        assert "both a URL and a token" in str(_expect_raises(ValueError, call))
    assert not w.given and not w.other and not w.tunnels and not w.children, (w.given, w.other, w.tunnels, w.children)


def url_without_token_is_refused(w) -> None:
    _refuses_half_an_address(w, url=w.given_url)


def token_without_url_is_refused(w) -> None:
    _refuses_half_an_address(w, token=GIVEN)


def empty_token_is_refused(w) -> None:
    _refuses_half_an_address(w, url=w.given_url, token="")


def _cli(*argv: str) -> dict:
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert remote.main(list(argv)) == 0, out.getvalue()
    return json.loads(out.getvalue())


def command_line_status_and_stop(w) -> None:
    state = _write_state(w.tmp / "worker_state.json", w.other_url)
    assert _cli("--state-file", str(state), "status") == {"status": "running"}
    assert _cli("--state-file", str(state), "stop")["stop_status"] == "stopped"
    assert w.other == [("/health", OTHER), ("/shutdown", OTHER)], w.other
    assert not w.children and not w.tunnels


def command_line_status_and_stop_of_a_colab_session(w) -> None:
    state = _colab_state(w.default, "http://127.0.0.1:9")
    assert _cli("status") == {"status": "running"}
    stopped = _cli("stop")
    assert stopped["stop_status"] == "stopped" and stopped["status"] == "shutting_down", stopped
    assert w.other == [("/health", OTHER), ("/shutdown", OTHER)], w.other
    assert len(w.tunnels) == 2 and w.children == [["colab", "stop", "-s", "pawmusic"]], (w.tunnels, w.children)
    assert "token" not in json.loads(state.read_text(encoding="utf-8"))


def _stop(w, **given) -> dict:
    state = _colab_state(w.default, w.other_url)
    args = argparse.Namespace(**{"url": None, "token": None, "state_file": None, "session": None,
                                 "colab_bin": "colab", "keep_vm": False, **given})
    before = state.read_text(encoding="utf-8")
    result = remote.stop_colab_session(args)
    assert state.read_text(encoding="utf-8") == before, "the saved session's state changed"
    assert not w.other and not w.tunnels and not w.children, (w.other, w.tunnels, w.children)
    return result


def stopping_a_given_worker_leaves_a_saved_session_alone(w) -> None:
    for environment in (
        {},
        {"PAWMUSIC_WORKER_STATE": str(w.default)},
        {"PAWMUSIC_REMOTE_URL": w.other_url, "PAWMUSIC_REMOTE_TOKEN": OTHER},
    ):
        for keep_vm in (False, True):
            w.given.clear()
            with mock.patch.dict(os.environ, environment):
                result = _stop(w, url=w.given_url, token=GIVEN, keep_vm=keep_vm)
            assert w.given == [("/shutdown", GIVEN)], w.given
            assert result["session"] is None and result["status"] == "shutting_down", result


def stopping_with_half_an_address_stops_nothing(w) -> None:
    for half in ({"url": w.given_url}, {"token": GIVEN}):
        result = _stop(w, **half)
        assert not w.given and result["stop_status"] == "stop_failed", (w.given, result)
        assert "both a URL and a token" in result["worker_shutdown_note"], result


def stopping_a_given_worker_and_a_session_is_refused(w) -> None:
    for also in ({"session": "pawmusic"}, {"state_file": w.default}):
        _expect_raises(ValueError, _stop, w, url=w.given_url, token=GIVEN, **also)
        assert not w.given and not w.other and not w.children, (w.given, w.other, w.children)


def a_state_file_never_names_the_tunnel_program(w) -> None:
    key = w.tmp / "ssh_key"
    key.write_text("not a real key", encoding="utf-8")
    _write_state(w.default, w.other_url, session="pawmusic", ssh_key=str(key), colab_bin=str(w.tmp / "made-up-program"))
    assert _cli("status") == {"status": "running"}
    assert [call[0] for call in w.tunnels] == ["colab"], w.tunnels
    assert _cli("stop")["stop_status"] == "stopped"
    assert w.children == [["colab", "stop", "-s", "pawmusic"]], w.children


def a_state_file_cannot_add_to_the_tunnel_command(w) -> None:
    _write_state(w.default, w.other_url, session="pawmusic", ssh_key='x"; touch made-up; "', colab_bin="colab")
    args = argparse.Namespace(url=None, token=None, state_file=None)
    assert "SSH key" in str(_expect_raises(ValueError, remote._client_from_args, args))
    assert not w.tunnels and not w.children, (w.tunnels, w.children)


failures = []
for case in (
    a_state_file_never_names_the_tunnel_program, a_state_file_cannot_add_to_the_tunnel_command,
    stopping_a_given_worker_leaves_a_saved_session_alone, stopping_with_half_an_address_stops_nothing,
    stopping_a_given_worker_and_a_session_is_refused,
    given_address_over_environment, given_address_over_state_files, given_address_over_running_colab_session,
    given_address_never_searches_drive, url_without_token_is_refused, token_without_url_is_refused,
    empty_token_is_refused, command_line_status_and_stop, command_line_status_and_stop_of_a_colab_session,
):
    try:
        with _two_workers() as workers:
            case(workers)
    except (Exception, SystemExit) as exc:
        failures.append(f"{case.__name__}: {type(exc).__name__}: {str(exc)[:200]}")
assert not failures, "\n".join(failures)


# 5. A dropped answer. The real worker runtime behind a handler that can close a connection instead of
# answering, as a broken tunnel does: what was generated is fetched, and nothing is generated twice.
def a_dropped_answer_does_not_lose_a_job() -> None:
    import worker_server

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        runtime = worker_server.WorkerRuntime(
            token="t", work_dir=folder / "work", nvme_dir=folder / "nvme", drive_dir=None,
            policy="commercial", enable_test_engine=True,
        )
        drop = {"GET": 0, "POST": 0}

        class Flaky(worker_server.make_handler(runtime)):
            def _send_json(self, code, payload):
                if self.path.startswith("/jobs") and drop[self.command]:
                    drop[self.command] -= 1
                    self.close_connection = True
                    return
                super()._send_json(code, payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Flaky)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            client = remote.RemoteClient(f"http://127.0.0.1:{server.server_address[1]}", "t", timeout=10.0)
            client.pause_s = 0.01
            song = folder / "Song"
            project.init_song(song, name="Synthetic Harbour", bpm=120.0, bars=1)
            made = lambda: len(runtime._jobs)

            # Polls that go unanswered are asked again.
            drop["GET"] = 3
            first = remote.remote_generate(client, song, "one", "soft pad", duration=2.0, engine="test-stub")
            assert made() == 1 and not drop["GET"] and first["track"]["source"].startswith("recordings/")
            assert not list((song / ".paw_cache" / "remote").glob("*.json")), "an installed job is still noted"

            # The worker goes away for longer than that: asking again fetches the same job.
            drop["GET"] = remote.MAX_DROPPED
            error = _expect_raises(ConnectionError, remote.remote_generate, client, song, "two", "low drone",
                                   duration=2.0, engine="test-stub")
            assert "not generated a second time" in str(error) and made() == 2
            remote.remote_generate(client, song, "two", "low drone", duration=2.0, engine="test-stub")
            assert made() == 2, "asking again generated a second time"

            # The answer to the request itself is lost: the worker knows the request number.
            drop["POST"] = 1
            _expect_raises(Exception, remote.remote_generate, client, song, "three", "bell", duration=2.0, engine="test-stub")
            assert made() == 3
            remote.remote_generate(client, song, "three", "bell", duration=2.0, engine="test-stub")
            assert made() == 3 and "three" in project.load_song(song)["tracks"]
        finally:
            server.shutdown()
            server.server_close()
            runtime._stop_event.set()


a_dropped_answer_does_not_lose_a_job()

print("PASS remote")
