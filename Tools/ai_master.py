"""Optional SonicMaster AI remaster layer for the deterministic master.

SonicMaster is a flow-matching generative model for restoration and mastering
with text control. It regenerates audio; it does not score or rank anything.
This is an optional second mastering layer: the engine's own deterministic
master at renders/<tag>/master.wav always stays in place, is never modified and
is never replaced by this layer.

The studio never downloads weights, installs packages or accepts licences. The
owner installs SonicMaster, the gated stabilityai/stable-audio-open-1.0 VAE and
google/flan-t5-large, then points the environment variable
PAWMUSIC_SONICMASTER_CMD at a command that reads {input} (a WAV) and writes
{output} (a WAV). {prompt} is optional text control.

Nothing in the render, export, candidate or snapshot paths calls this module.
It runs only when a user explicitly asks for an AI remaster.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import project

ENV_VAR = "PAWMUSIC_SONICMASTER_CMD"
AI_MASTER_FILENAME = "master.ai.wav"
AI_META_FILENAME = "master.ai.json"
MASTER_FILENAME = "master.wav"
DEFAULT_TIMEOUT_S = 1800
MAX_PROMPT_CHARS = 2000

_NOTE = (
    "Regenerates audio with a generative model rather than applying a measured chain. "
    "It carries no score or ranking and no claim that it is better. "
    "master.wav (the deterministic master) is unchanged."
)

_INSTALL_STEPS = [
    "SonicMaster mastering weights (Apache-2.0, about 3.45 GB).",
    "The gated stabilityai/stable-audio-open-1.0 VAE; accept its licence on Hugging Face yourself.",
    "google/flan-t5-large for text control.",
    "SonicMaster runs 44.1 kHz stereo in 30-second chunks with 10-second overlap; the command handles that itself.",
    "Set the environment variable PAWMUSIC_SONICMASTER_CMD to a command with {input}, {output} and {prompt} placeholders, for example: sonicmaster --input {input} --output {output} --prompt {prompt}",
]


class AiMasterError(RuntimeError):
    """Failure of the optional AI remaster layer, with a bridge error code."""

    def __init__(self, code: str, message: str, detail: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail


def install_instructions() -> dict[str, Any]:
    return {
        "env": ENV_VAR,
        "placeholders": ["{input}", "{output}", "{prompt}"],
        "licence": "Apache-2.0",
        "weights_gb": 3.45,
        "sample_rate_hz": 44100,
        "chunk_seconds": 30,
        "overlap_seconds": 10,
        "steps": list(_INSTALL_STEPS),
    }


def _install_hint(prefix: str | None = None) -> str:
    # Kept under 300 characters: the studio's HTTP layer keeps error messages to that length.
    # The full install steps are returned by describe() for the UI and the GET route.
    if prefix is None:
        return (
            "SonicMaster is not configured. Install SonicMaster (Apache-2.0, 3.45 GB), "
            "stabilityai/stable-audio-open-1.0 VAE and google/flan-t5-large yourself; "
            "studio never downloads weights, installs packages or accepts licences. "
            "Set " + ENV_VAR + "={input},{output},{prompt}."
        )
    return (
        prefix
        + " Install SonicMaster (Apache-2.0, 3.45 GB), stabilityai/stable-audio-open-1.0 VAE and "
        "google/flan-t5-large; studio never downloads weights, installs packages or accepts licences. "
        "Set " + ENV_VAR + " with {input}, {output}, {prompt}."
    )


def command_template() -> str:
    return os.environ.get(ENV_VAR, "").strip()


def is_configured() -> bool:
    return bool(command_template())


def _render_folder(song_dir: Path | str, tag: str) -> Path:
    root = Path(song_dir).resolve()
    name = str(tag)
    if not name or name.startswith(".") or ".." in name or "/" in name or "\\" in name:
        raise AiMasterError("invalid_name", "Invalid render tag.")
    folder = (root / "renders" / name).resolve()
    if folder != root and not folder.is_relative_to(root):
        raise AiMasterError("invalid_name", "Invalid render tag.")
    return folder


def compare_tag(tag: str) -> str:
    """Synthetic compare tag that lets the existing A/B player resolve master.ai.wav."""
    return str(tag) + ".ai"


def base_tag_of_compare(tag: str) -> str | None:
    if isinstance(tag, str) and tag.endswith(".ai") and len(tag) > 3:
        return tag[:-3]
    return None


def _split_template(template: str) -> list[str]:
    # Split the configured command first, so prompts and filenames stay data.
    parts = shlex.split(template, posix=(os.name != "nt"))
    out = []
    for part in parts:
        if len(part) >= 2 and part[0] == part[-1] and part[0] in "\"'":
            part = part[1:-1]
        out.append(part)
    return out


def _run_command(template: str, input_path: Path, output_path: Path, prompt: str) -> None:
    # Windows sandbox directories can contain literal braces. Substitute only
    # documented tokens, in one pass so substituted text stays literal.
    values = {"input": str(input_path), "output": str(output_path), "prompt": prompt}
    try:
        if "{input}" not in template or "{output}" not in template:
            raise ValueError("missing input or output")
        argv = []
        for part in _split_template(template):
            token = re.fullmatch(r"(?:--?[\w-]+=)?\{(\w+)\}", part)
            if token and token[1] not in values:
                raise ValueError("unknown placeholder")
            argv.append(re.sub(r"\{(input|output|prompt)\}", lambda m: values[m[1]], part))
    except ValueError as exc:
        raise AiMasterError(
            "ai_unconfigured",
            _install_hint(f"Missing or unknown placeholder in {ENV_VAR}."),
        ) from exc
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=DEFAULT_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError as exc:
        raise AiMasterError(
            "ai_unconfigured",
            _install_hint(f"{ENV_VAR} command not found: {os.path.basename(argv[0])[:24]}."),
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AiMasterError(
            "ai_failed",
            f"The SonicMaster command did not finish within {DEFAULT_TIMEOUT_S} seconds.",
        ) from exc
    except OSError as exc:
        raise AiMasterError(
            "ai_unconfigured",
            _install_hint(f"{ENV_VAR} could not start: {type(exc).__name__}."),
        ) from exc
    if completed.returncode != 0:
        tail = ((completed.stderr or "") + "\n" + (completed.stdout or "")).strip()
        tail = tail[-300:]
        raise AiMasterError(
            "ai_failed",
            f"The SonicMaster command exited with code {completed.returncode}.",
            tail,
        )


@contextmanager
def _publish_lock(folder: Path):
    # Share the render publisher's lock only for the final hash check and swap.
    lock = folder / ".publishing"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise AiMasterError("ai_failed", "The render is being published. Try again when it finishes.") from exc
    try:
        yield
    finally:
        lock.rmdir()


def _partial_render(folder: Path) -> bool:
    receipt = folder / "render_receipt.json"
    if not receipt.is_file():
        return False  # Standalone deterministic WAVs may predate receipts.
    try:
        data = json.loads(receipt.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return True
    return not isinstance(data, dict) or bool(data.get("partial") or data.get("track_errors"))


def _validate_wav(path: Path, expected_seconds: float | None = None) -> dict[str, Any]:
    try:
        import numpy as np
        import soundfile as sf
    except Exception as exc:
        raise AiMasterError("ai_failed", "soundfile is needed to check the AI remaster WAV.", f"{type(exc).__name__}: {exc}") from exc
    try:
        info = sf.info(str(path))
        if info.format not in {"WAV", "WAVEX", "RF64"} or info.frames <= 0 or info.channels != 2:
            raise AiMasterError("ai_failed", "Mastering requires a nonempty stereo WAV.")
        if expected_seconds is not None:
            if info.samplerate not in (44100, 48000):
                raise AiMasterError("ai_failed", "The AI remaster must be 44.1 or 48 kHz.")
            # Allow resampling or padding drift up to 1%, capped at 100 ms.
            if abs(info.duration - expected_seconds) > min(0.1, expected_seconds * 0.01):
                raise AiMasterError("ai_failed", "The AI remaster length does not match the deterministic master.")
        for block in sf.blocks(str(path), blocksize=65536, dtype="float32"):
            if not np.isfinite(block).all():
                raise AiMasterError("ai_failed", "The WAV contains non-finite samples.")
    except AiMasterError:
        raise
    except Exception as exc:
        raise AiMasterError(
            "ai_failed",
            "Mastering requires readable WAV audio.",
            f"{type(exc).__name__}: {exc}"[:300],
        ) from exc
    return {
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "frames": int(info.frames),
        "seconds": round(info.frames / float(info.samplerate), 4),
    }


def describe(song_dir: Path | str, tag: str = "studio") -> dict[str, Any]:
    """Read the state of the AI remaster layer for one render tag without running anything."""
    folder = _render_folder(song_dir, tag)
    output = folder / AI_MASTER_FILENAME
    master = folder / MASTER_FILENAME
    exists = output.is_file()
    result: dict[str, Any] | None = None
    if exists:
        meta: dict[str, Any] | None = None
        meta_path = folder / AI_META_FILENAME
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:
                meta = None
        if meta is None:
            meta = {"tag": str(tag), "layer": "sonicmaster", "output": AI_MASTER_FILENAME, "prompt": ""}
            try:
                meta.update(_validate_wav(output))
            except AiMasterError as exc:
                meta["validation_error"] = str(exc)
        result = meta
    partial = _partial_render(folder)
    stale = exists and (
        partial or (folder / ".publishing").exists() or not master.is_file() or not result or not result.get("input_sha256")
        or result["input_sha256"] != project.file_sha256(master)
        or result.get("output_sha256") != project.file_sha256(output)
    )
    return {
        "tag": str(tag),
        "layer": "sonicmaster",
        "configured": is_configured(),
        "env": ENV_VAR,
        "exists": exists,
        "partial": partial,
        "stale": stale,
        "output": AI_MASTER_FILENAME,
        "output_path": f"renders/{tag}/{AI_MASTER_FILENAME}" if exists else "",
        "master": MASTER_FILENAME,
        "master_exists": master.is_file(),
        "comparison_tag": compare_tag(tag),
        "result": result,
        "install": install_instructions(),
        "note": _NOTE,
    }


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".master.ai.meta.", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def run_master_ai(song_dir: Path | str, tag: str = "studio", prompt: str = "") -> dict[str, Any]:
    """Run the configured SonicMaster command on the deterministic master of one tag.

    The deterministic master is copied to a temporary input file, so a command that
    touches its input cannot alter renders/<tag>/master.wav. The result is written to
    renders/<tag>/master.ai.wav and nothing else in the render folder is replaced.
    """
    folder = _render_folder(song_dir, tag)
    master = folder / MASTER_FILENAME
    if not master.is_file():
        raise AiMasterError(
            "render_missing",
            f"There is no deterministic master at renders/{tag}/master.wav. Render the song first; the AI layer works from that master.",
        )
    if (folder / ".publishing").exists():
        raise AiMasterError("ai_failed", "The render is being published. Try again when it finishes.")
    if _partial_render(folder):
        raise AiMasterError("ai_failed", "The render is incomplete. Resolve track errors and render again before mastering.")
    template = command_template()
    if not template:
        raise AiMasterError("ai_unconfigured", _install_hint())
    if prompt is None:
        prompt_text = ""
    elif isinstance(prompt, str):
        prompt_text = prompt
    else:
        raise AiMasterError("invalid_value", "The prompt must be text.")
    if len(prompt_text) > MAX_PROMPT_CHARS:
        raise AiMasterError("invalid_value", f"The prompt must be at most {MAX_PROMPT_CHARS} characters.")

    output = folder / AI_MASTER_FILENAME
    with tempfile.TemporaryDirectory(prefix=".master.ai.", dir=folder) as temp:
        tmp_input = Path(temp) / ".master.ai.in.wav"
        tmp_output = Path(temp) / ".master.ai.out.wav"
        shutil.copyfile(master, tmp_input)
        source = _validate_wav(tmp_input)
        input_hash = project.file_sha256(tmp_input)
        _run_command(template, tmp_input, tmp_output, prompt_text)
        if not tmp_output.is_file():
            raise AiMasterError(
                "ai_failed",
                f"The SonicMaster command finished but did not write its output WAV for {AI_MASTER_FILENAME}.",
            )
        if tmp_output.stat().st_size == 0:
            raise AiMasterError("ai_failed", "The SonicMaster command wrote an empty output WAV.")
        if tmp_output.is_symlink():
            raise AiMasterError("ai_failed", "The AI remaster must be a regular WAV file.")
        info = _validate_wav(tmp_output, source["frames"] / source["sample_rate"])
        stat = tmp_output.stat()
        metadata = {
            "tag": str(tag),
            "layer": "sonicmaster",
            "output": AI_MASTER_FILENAME,
            "output_path": f"renders/{tag}/{AI_MASTER_FILENAME}",
            "input": MASTER_FILENAME,
            "input_path": f"renders/{tag}/{MASTER_FILENAME}",
            "input_sha256": input_hash,
            "output_sha256": project.file_sha256(tmp_output),
            "comparison_tag": compare_tag(tag),
            "prompt": prompt_text,
            "bytes": stat.st_size,
            "modified_at": stat.st_mtime,
            **info,
            "note": _NOTE,
        }
        meta = folder / AI_META_FILENAME
        backup = Path(temp) / "previous.json"
        with _publish_lock(folder):
            if _partial_render(folder) or not master.is_file() or project.file_sha256(master) != input_hash:
                raise AiMasterError("ai_failed", "The render changed during mastering. Run the AI remaster again.")
            if meta.is_file():
                shutil.copyfile(meta, backup)
            _write_json_atomic(meta, metadata)
            try:
                os.replace(tmp_output, output)
            except OSError:
                if backup.exists():
                    os.replace(backup, meta)
                else:
                    meta.unlink(missing_ok=True)
                raise
    return describe(song_dir, tag)
