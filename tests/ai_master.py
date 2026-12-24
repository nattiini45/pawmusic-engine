"""Verification suite for the optional SonicMaster AI remaster layer (Tools/ai_master.py).

Covers: refusal when unconfigured with exact install instructions, explicit run
writing renders/<tag>/master.ai.wav while renders/<tag>/master.wav stays
byte-identical, prompt and paths passed as single arguments, failure handling
that preserves the previous AI remaster, input-copy isolation, read without
running, and that no render, candidate or export path invokes the layer.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

import ai_master
import daw
import project

S = 48000


def _expect_raises(exc_type: type[BaseException], fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} from {getattr(fn, '__name__', fn)}, but call succeeded")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


FAKE_SCRIPT = '''import hashlib, json, sys
from pathlib import Path
import soundfile as sf

MODE = {mode!r}
LOG = Path({log!r})
args = sys.argv[1:]

def val(flag):
    return args[args.index(flag) + 1]

inp = Path(val("--input"))
out = Path(val("--output"))
prompt_arg = val("--prompt")
prompt = Path(prompt_arg).read_text(encoding="utf-8") if Path(prompt_arg).is_file() else prompt_arg
entry = {{
    "argv": args,
    "input": str(inp),
    "output": str(out),
    "prompt": prompt,
    "prompt_arg": prompt_arg,
    "input_exists": inp.is_file(),
    "input_sha256": hashlib.sha256(inp.read_bytes()).hexdigest() if inp.is_file() else "",
}}
with LOG.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(entry) + "\\n")

if MODE == "fail":
    sys.stderr.write("simulated SonicMaster failure")
    sys.exit(3)
if MODE == "nooutput":
    sys.exit(0)

audio, sr = sf.read(str(inp), always_2d=True, dtype="float32")
if MODE == "tamper":
    # A misbehaving command touches its input: only the temporary copy may change.
    data = bytearray(inp.read_bytes())
    data[-1] ^= 0xFF
    inp.write_bytes(bytes(data))
sf.write(str(out), audio * 0.5, sr, subtype="FLOAT")
'''


def make_script(folder: Path, name: str, mode: str, log: Path) -> Path:
    path = folder / name
    path.write_text(FAKE_SCRIPT.format(mode=mode, log=str(log)), encoding="utf-8", newline="\n")
    return path


def template_for(script: Path) -> str:
    return '"' + sys.executable + '" "' + str(script) + '" --input {input} --output {output} --prompt {prompt}'


with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    scripts = tmp_path / "scripts local model"
    scripts.mkdir()
    log = tmp_path / "calls.jsonl"

    song_dir = tmp_path / "AiSong"
    project.init_song(song_dir, name="AI Song", bpm=120.0, key="C", bars=1)
    t = np.arange(int(1.0 * S), dtype=np.float32) / S
    tone = np.stack([0.2 * np.sin(2 * math.pi * 220.0 * t), 0.15 * np.sin(2 * math.pi * 330.0 * t)], axis=1)
    sf.write(str(song_dir / "stems/tone.wav"), tone, S, subtype="FLOAT")
    project.add_track(song_dir, "tone", "stem", "stems/tone.wav")
    s = project.load_song(song_dir)
    s["master"]["ceiling_db"] = None
    s["master"].pop("fx", None)
    project.save_song(song_dir, s)

    # Render once through the deterministic engine; this is the master the layer reads.
    r1 = daw.render_song(song_dir, tag="t1", encode_flac=False, measure_loudness=False)
    master = Path(r1["master_wav"])
    assert master.is_file()
    master_bytes = master.read_bytes()
    master_sha = _sha(master)
    master_mtime = master.stat().st_mtime_ns
    folder = master.parent
    ai_path = folder / ai_master.AI_MASTER_FILENAME

    # 1. Unconfigured: refuse cleanly, name what to install and where, touch nothing.
    with patch.dict(os.environ, {"PAWMUSIC_SONICMASTER_CMD": ""}, clear=False):
        assert not ai_master.is_configured()
        err = _expect_raises(ai_master.AiMasterError, ai_master.run_master_ai, song_dir, "t1", "warm")
        assert err.code == "ai_unconfigured", err.code
        for needle in (
            "PAWMUSIC_SONICMASTER_CMD",
            "SonicMaster",
            "3.45 GB",
            "stable-audio-open-1.0",
            "flan-t5-large",
            "Apache-2.0",
            "never downloads weights",
            "installs packages",
            "accepts licences",
            "{input}",
            "{output}",
        ):
            assert needle in err.message, f"refusal message should name {needle!r}: {err.message}"
        listed = ai_master.describe(song_dir, "t1")
        assert listed["configured"] is False and listed["exists"] is False
        assert listed["install"]["env"] == "PAWMUSIC_SONICMASTER_CMD"
        assert any("flan-t5-large" in step for step in listed["install"]["steps"])
        assert not ai_path.is_file(), "unconfigured layer must not write master.ai.wav"
        assert master.read_bytes() == master_bytes

        # Missing deterministic master is refused even when a command is configured.
        with patch.dict(os.environ, {"PAWMUSIC_SONICMASTER_CMD": template_for(make_script(scripts, "ok_missing.py", "normal", log))}):
            missing = _expect_raises(ai_master.AiMasterError, ai_master.run_master_ai, song_dir, "never-rendered", "")
            assert missing.code == "render_missing", missing.code
            assert "master.wav" in missing.message

    # 2. Explicit run: writes master.ai.wav, leaves master.wav byte-identical.
    normal_script = make_script(scripts, "ok.py", "normal", log)
    prompt = "A singer's warm bus & gentle glue"
    with patch.dict(os.environ, {"PAWMUSIC_SONICMASTER_CMD": template_for(normal_script)}):
        assert ai_master.is_configured()
        result = ai_master.run_master_ai(song_dir, "t1", prompt)
        assert result["exists"] is True
        assert result["configured"] is True
        assert result["output"] == "master.ai.wav"
        assert result["output_path"] == "renders/t1/master.ai.wav"
        assert result["comparison_tag"] == "t1.ai"
        meta = result["result"]
        assert meta["input_sha256"] == master_sha and result["stale"] is False
        assert meta["prompt"] == prompt
        assert meta["sample_rate"] == S and meta["channels"] == 2 and meta["frames"] > 0
        assert meta["layer"] == "sonicmaster"
        assert "master.wav" in meta["note"]
        assert ai_path.is_file()
        assert (folder / ai_master.AI_META_FILENAME).is_file()

        # The deterministic master was not touched at all.
        assert master.read_bytes() == master_bytes, "master.wav must stay byte-identical"
        assert _sha(master) == master_sha
        assert master.stat().st_mtime_ns == master_mtime, "master.wav mtime must not change"

        # The AI output is a readable WAV distinct from the deterministic master.
        assert ai_path.read_bytes() != master_bytes
        ai_audio, ai_sr = sf.read(str(ai_path), always_2d=True, dtype="float32")
        det_audio, det_sr = sf.read(str(master), always_2d=True, dtype="float32")
        assert ai_sr == det_sr == S
        assert ai_audio.shape == det_audio.shape
        assert float(np.max(np.abs(ai_audio - det_audio * 0.5))) < 1e-4

        # The command received the prompt as one literal argument and a copy of the master.
        calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        assert len(calls) == 1, calls
        call = calls[0]
        assert call["prompt"] == prompt, call
        assert call["input_exists"] is True
        assert call["input_sha256"] == master_sha, "input should be a copy with the master bytes"
        assert Path(call["input"]).resolve() != master.resolve(), "master.wav must not be passed directly as input"
        assert not Path(call["input"]).exists(), "temporary input copy must be removed"
        assert not Path(call["output"]).exists(), "temporary output must be moved to master.ai.wav"
        leftovers = [p.name for p in folder.iterdir() if p.name.startswith(".master.ai.")]
        assert leftovers == [], leftovers

        # 3. Reading the last result never runs the command again.
        before_log = log.read_text(encoding="utf-8")
        read = ai_master.describe(song_dir, "t1")
        assert read["exists"] is True and read["result"]["prompt"] == prompt
        assert log.read_text(encoding="utf-8") == before_log, "describe must not invoke the command"

        # 4. A failing command leaves the previous AI remaster and master.wav intact.
        ai_bytes = ai_path.read_bytes()
        for mode, name, code in (("fail", "fail.py", "ai_failed"), ("nooutput", "nooutput.py", "ai_failed")):
            failing = make_script(scripts, name, mode, log)
            with patch.dict(os.environ, {"PAWMUSIC_SONICMASTER_CMD": template_for(failing)}):
                failed = _expect_raises(ai_master.AiMasterError, ai_master.run_master_ai, song_dir, "t1", prompt)
                assert failed.code == code, failed.code
            assert ai_path.read_bytes() == ai_bytes, "a failed run must not replace the last AI remaster"
            assert master.read_bytes() == master_bytes
            leftovers = [p.name for p in folder.iterdir() if p.name.startswith(".master.ai.")]
            assert leftovers == [], leftovers

        # 5. A command that mutates its input cannot alter master.wav (it receives a copy).
        tamper = make_script(scripts, "tamper.py", "tamper", log)
        with patch.dict(os.environ, {"PAWMUSIC_SONICMASTER_CMD": template_for(tamper)}):
            tampered = ai_master.run_master_ai(song_dir, "t1", "tamper test")
        assert tampered["exists"] is True
        assert master.read_bytes() == master_bytes, "the command must never reach master.wav"
        assert master.stat().st_mtime_ns == master_mtime

        def fake_output(template, source, output, prompt, work_dir):
            samples, rate = sf.read(source, always_2d=True)
            if prompt == "short":
                samples = samples[:1]
            if prompt == "changed":
                master.write_bytes(master_bytes + b"changed")
            if prompt == "nan":
                samples[0, 0] = float("nan")
            if prompt == "mono":
                samples = samples[:, 0]
            if prompt == "rate":
                rate = 8000
                samples = samples[::6]
            if prompt == "44100":
                rate = 44100
                samples = samples[:round(len(samples) * rate / S)]
            sf.write(output, samples, rate, format="FLAC" if prompt == "flac" else "WAV",
                     subtype="PCM_16" if prompt == "flac" else "FLOAT")

        with patch.object(ai_master, "_run_command", side_effect=fake_output) as run:
            meta_path = folder / ai_master.AI_META_FILENAME
            previous = ai_path.read_bytes(), meta_path.read_bytes()
            for mode in ("short", "nan", "mono", "rate", "flac"):
                failure = _expect_raises(ai_master.AiMasterError, ai_master.run_master_ai, song_dir, "t1", mode)
                assert failure.code == "ai_failed", mode
                assert (ai_path.read_bytes(), meta_path.read_bytes()) == previous
            receipt = folder / "render_receipt.json"
            original = receipt.read_bytes()
            receipt.write_text(json.dumps({"track_errors": {"lead": "failed"}}), encoding="utf-8")
            run.reset_mock()
            _expect_raises(ai_master.AiMasterError, ai_master.run_master_ai, song_dir, "t1")
            run.assert_not_called()
            assert ai_master.describe(song_dir, "t1")["stale"]
            receipt.write_text(json.dumps({"partial": True}), encoding="utf-8")
            _expect_raises(ai_master.AiMasterError, ai_master.run_master_ai, song_dir, "t1")
            run.assert_not_called()
            receipt.write_bytes(original)
            lock = folder / ".publishing"
            lock.mkdir()
            _expect_raises(ai_master.AiMasterError, ai_master.run_master_ai, song_dir, "t1")
            run.assert_not_called()
            lock.rmdir()
            _expect_raises(ai_master.AiMasterError, ai_master.run_master_ai, song_dir, "t1", "changed")
            assert (ai_path.read_bytes(), meta_path.read_bytes()) == previous
            master.write_bytes(master_bytes)
            with patch.object(ai_master, "_write_json_atomic", side_effect=OSError("disk full")):
                _expect_raises(OSError, ai_master.run_master_ai, song_dir, "t1", "44100")
            assert (ai_path.read_bytes(), meta_path.read_bytes()) == previous
            replace = os.replace

            def reject_wav(source, target):
                if target == ai_path:
                    raise PermissionError("locked")
                return replace(source, target)

            with patch.object(os, "replace", side_effect=reject_wav):
                _expect_raises(PermissionError, ai_master.run_master_ai, song_dir, "t1", "44100")
            assert (ai_path.read_bytes(), meta_path.read_bytes()) == previous
            assert ai_master.run_master_ai(song_dir, "t1", "44100")["result"]["sample_rate"] == 44100
            master.write_bytes(master_bytes + b"changed")
            assert ai_master.describe(song_dir, "t1")["stale"]
            master.write_bytes(master_bytes)

        # 6. A template with an unknown placeholder refuses through the same install message.
        with patch.dict(os.environ, {"PAWMUSIC_SONICMASTER_CMD": template_for(normal_script) + " --bogus {nope}"}):
            bad_template = _expect_raises(ai_master.AiMasterError, ai_master.run_master_ai, song_dir, "t1", "")
            assert bad_template.code == "ai_unconfigured"
            assert "unknown placeholder" in bad_template.message

    # 7. Never implicit: render/candidate/export paths do not invoke the layer.
    marker_log = tmp_path / "implicit.jsonl"
    marker_script = make_script(scripts, "marker.py", "normal", marker_log)
    with patch.dict(os.environ, {"PAWMUSIC_SONICMASTER_CMD": template_for(marker_script)}):
        r2 = daw.render_song(song_dir, tag="t2", encode_flac=False, measure_loudness=False)
        assert Path(r2["master_wav"]).read_bytes() == master_bytes, "deterministic renders stay byte-identical"
        # A fresh render of the song after the AI run equals the master rendered before it.
        assert _sha(Path(r2["master_wav"])) == master_sha
        daw.render_master_candidates(song_dir, "t2", [{"id": "quiet", "label": "Quiet", "master": {"normalize": True, "loudness_target_lufs": -18.0, "true_peak_ceiling_dbtp": -1.0}}])
        daw.export_dawproject(song_dir, tmp_path / "out.dawproject", tag="t2")
        assert not marker_log.exists(), "render, candidate or export path invoked the AI remaster command"
        assert not (song_dir / "renders" / "t2" / "master.ai.wav").exists()
        json.loads((song_dir / "renders" / "t2" / "master_candidates.json").read_text(encoding="utf-8"))

    # 8. Static guard: only the explicit command references the layer.
    for name in ("daw.py", "project.py"):
        text = (ROOT / "Tools" / name).read_text(encoding="utf-8")
        for token in ("ai_master", "SONICMASTER", "master_ai", "master.ai.wav"):
            assert token not in text, f"Tools/{name} must not reference the AI remaster layer ({token})"
    helper_path = ROOT / "integrations" / "minimax-code" / "miniapp" / "node" / "pawmusic_helper.py"
    helper_tree = ast.parse(helper_path.read_text(encoding="utf-8"))
    for node in ast.walk(helper_tree):
        if isinstance(node, ast.FunctionDef) and node.name != "cmd_master_ai":
            for child in ast.walk(node):
                if isinstance(child, ast.Name) and child.id in ("ai_master", "run_master_ai"):
                    raise AssertionError(f"helper function {node.name} references the AI remaster layer")
                if isinstance(child, ast.Attribute) and child.attr in ("run_master_ai",):
                    raise AssertionError(f"helper function {node.name} references {child.attr}")
    hashes = {name: (ROOT / "Tools" / name).read_text(encoding="utf-8") for name in ("daw.py", "project.py")}
    assert hashes["daw.py"] and hashes["project.py"]

    # 9. A prompt can never become an option or a chained command: the studio
    # writes it to a file and passes only that path. A batch file is not a
    # program at all, and a generated path may not carry command-line syntax.
    with tempfile.TemporaryDirectory() as probe:
        probe_dir = Path(probe)
        work = probe_dir / "work"
        work.mkdir()
        source = probe_dir / "in.wav"
        source.write_bytes(b"inert")
        target = probe_dir / "out.wav"
        batch = probe_dir / "sonic.bat"
        batch.write_text("@echo off\r\necho %* > \"%~dp0args.txt\"\r\n", encoding="utf-8")
        batch_template = '"' + str(batch) + '" --input {input} --output {output} --prompt {prompt}'
        refused = _expect_raises(ai_master.AiMasterError, ai_master._run_command, batch_template, source, target, "p", work)
        assert refused.code == "ai_unconfigured", refused.code
        assert "executable" in refused.message, refused.message
        recorder = probe_dir / "record.py"
        recorder.write_text(
            "import json, sys\nfrom pathlib import Path\n"
            "Path(sys.argv[0]).with_suffix('.argv').write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n",
            encoding="utf-8",
        )
        template = '"' + sys.executable + '" "' + str(recorder) + '" --input {input} --output {output} --prompt {prompt}'
        for payload in ("&echo>PWNED_MARKER", "x&echo>PWNED2", "--require=mod.js", "-EncodedCommand ZWNobyBwcw=="):
            ai_master._run_command(template, source, target, payload, work)
            recorded = recorder.with_suffix(".argv").read_text(encoding="utf-8")
            assert payload not in recorded, recorded
            received = json.loads(recorded)
            prompt_arg = received[received.index("--prompt") + 1]
            assert Path(prompt_arg).read_text(encoding="utf-8") == payload
        for char in ("\n", "\r"):
            folder = probe_dir / ("song" + char + "folder")
            unsafe = _expect_raises(ai_master.AiMasterError, ai_master._run_command, template, folder / "in.wav", folder / "out.wav", "p", work)
            assert unsafe.code == "ai_unconfigured", unsafe.code
            assert "single line" in unsafe.message, unsafe.message
        for name in ("Rock & Roll", "Don't Stop (live) $1!"):
            folder = probe_dir / name
            ai_master._run_command(template, folder / "in.wav", folder / "out.wav", "p", work)
            received = json.loads(recorder.with_suffix(".argv").read_text(encoding="utf-8"))
            assert received[1] == str(folder / "in.wav") and received[3] == str(folder / "out.wav"), received
        assert not (probe_dir / "PWNED_MARKER").exists()

        recorder.write_text(
            "import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', "
            "'import pathlib, sys, time; time.sleep(0.5); pathlib.Path(sys.argv[1]).touch()', sys.argv[4]])\n",
            encoding="utf-8",
        )
        ai_master._run_command(template, source, target, "p", work)
        time.sleep(1.5)
        assert not target.exists(), "a background command survived SonicMaster"

    # 10. The SonicMaster command is bounded, and a program the wrapper starts
    # is stopped with it, so the bridge never hangs on it.
    with tempfile.TemporaryDirectory() as wait_dir:
        wait = Path(wait_dir)
        started = time.monotonic()
        template = '"' + sys.executable + '" "' + str(wait / "slow.py") + '" --input {input} --output {output} --prompt {prompt}'
        (wait / "slow.py").write_text(
            "import subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        with patch.object(ai_master, "DEFAULT_TIMEOUT_S", 1):
            slow_err = _expect_raises(ai_master.AiMasterError, ai_master._run_command, template, wait / "in.wav", wait / "out.wav", "p", wait)
        assert slow_err.code == "ai_failed", slow_err.code
        assert "1 seconds" in slow_err.message, slow_err.message
        assert time.monotonic() - started < 10, time.monotonic() - started

print("PASS ai_master")
