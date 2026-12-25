"""Symbolic MIDI generators, conditional audio engines, non-commercial gate, and local test stub."""

from __future__ import annotations

import atexit
import math
import os
import signal
import subprocess as sp

def _open_child(argv: list[str], **kwargs: Any) -> Any:
    """Launch through the engine's hidden-window helper when it is available."""
    try:
        from child_process import open_child
    except Exception:  # pragma: no cover - a worker without the engine Tools
        creationflags = kwargs.pop("creationflags", 0)
        if os.name == "nt" and os.environ.get("PAWMUSIC_STUDIO_CHILD") == "1":
            creationflags = creationflags | sp.CREATE_NO_WINDOW
        return sp.Popen(argv, creationflags=creationflags, **kwargs)
    return open_child(argv, **kwargs)
from pathlib import Path
from typing import Any

from .base import ACESTEP_TRACK_CLASSES, EngineAdapter, EngineSpec


# A bound on every spawn: the worker runs one job at a time.
PROGRAM_TIMEOUT_S = 1800

# The setting names one program the operator chose, and the engine passes only
# its own fixed options plus paths to files it wrote itself. No value from a
# request reaches the argument vector or the environment, so which program it
# is cannot be turned into code execution.


def _assert_safe_argument(value: str) -> None:
    # Arguments go to an executable as a list, without a shell, so every character of a file
    # name is literal. Only what no argument can carry whole is refused.
    for char in value:
        if char in "\r\n\x00":
            raise ValueError(f"Refusing to pass {value!r}: an argument must be a single line.")


def _is_windows_executable(path: str) -> bool:
    if os.path.splitext(path)[1].lower() not in (".exe", ".com"):
        return False
    try:
        with open(path, "rb") as handle:
            return handle.read(2) == b"MZ"
    except OSError:
        return False


def _windows_job(process: Any) -> Any:
    """Put the child in a job object that dies with its handle, descendants included."""
    try:
        import ctypes

        class _Basic(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _Extended(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _Basic),
                ("IoInfo", ctypes.c_byte * 48),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        attached = False
        try:
            attached = bool(kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
                            and kernel32.AssignProcessToJobObject(job, int(process._handle)))
        finally:
            if not attached:
                kernel32.CloseHandle(job)
        return job if attached else None
    except Exception:
        return None


_CREATE_SUSPENDED = 0x4


def _resume(process: Any) -> None:
    """Let a child that was started suspended run, now that it is in its job."""
    try:
        import ctypes

        resume = ctypes.WinDLL("ntdll").NtResumeProcess
        resume.argtypes = [ctypes.c_void_p]
        if resume(int(process._handle)) != 0:
            raise OSError("The configured program could not be started.")
    except BaseException:
        process.kill()
        raise


def _start_in_job(process: Any) -> Any:
    """Put a suspended child in its job, then let it run. One that cannot be held never runs."""
    job = None
    try:
        job = _windows_job(process)
        if job is None:
            raise OSError("The configured program could not be placed in a job object and was not run.")
        _resume(process)
    except BaseException:
        process.kill()
        process.wait()
        _close_job(job)
        raise
    return job


def _run_hidden(argv: list[str]) -> None:
    flags = {"creationflags": sp.CREATE_NO_WINDOW} if os.name == "nt" else {}
    process = _open_child(argv, stdin=sp.DEVNULL, stdout=sp.DEVNULL, stderr=sp.DEVNULL, **flags)
    try:
        process.wait(timeout=10)
    except sp.TimeoutExpired:
        process.kill()
        process.wait()


def _close_job(job: Any) -> None:
    if job is None:
        return
    try:
        import ctypes

        ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(job)
    except Exception:
        pass


def _stop_group(pid: int) -> None:
    # start_new_session makes the child's PID the group ID. The leader
    # may already be reaped, so looking up its group after wait() fails.
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # No members left.


# A model runs in a session of its own, out of reach of the terminal's Ctrl+C, so the worker ends it.
# Jobs run on a daemon thread, which never sees the interrupt: exit has to stop what is left.
_RUNNING: set[int] = set()


@atexit.register
def _stop_running() -> None:
    for pid in list(_RUNNING):
        _stop_group(pid)


def _kill_tree(process: Any, job: Any = None) -> str:
    """Terminate the child and its descendants; report how far that reached."""
    status = "none"
    if os.name == "nt":
        if job is not None:
            try:
                import ctypes

                ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(job)
                status = "tree"
            except Exception:
                status = "none"
        if status != "tree":
            try:
                # By full path: a bare name also finds a taskkill in the working folder.
                root = os.environ.get("SystemRoot") or "C:\\Windows"
                _run_hidden([os.path.join(root, "System32", "taskkill.exe"), "/T", "/F", "/PID", str(process.pid)])
                status = "child"
            except OSError:
                pass
    else:
        try:
            _stop_group(process.pid)
            status = "tree"
        except OSError:
            pass
    try:
        process.kill()
        if status == "none":
            status = "child"
    except OSError:
        pass
    try:
        process.wait(timeout=5)
    except sp.TimeoutExpired:
        return "none"
    return status


def _stopped_message(limit: Any, status: str) -> str:
    if status == "tree":
        return f"The configured program did not finish within {limit} seconds and was stopped."
    return f"The configured program did not finish within {limit} seconds; the program was stopped but processes it started may still be running."


def _value_file(work_dir: Path, name: str, value: Any) -> str:
    folder = Path(work_dir) / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + ".txt")
    path.write_text(str(value), encoding="utf-8", newline="\n")
    return str(path.resolve())


def _run_program(program: str, arguments: tuple[str, ...], work_dir: Path, paths: dict[str, str] | None = None, timeout: float = PROGRAM_TIMEOUT_S, **fields: Any) -> None:
    """Run the configured program with fixed options and generated paths only."""
    if len(program) > 1 and program[0] == program[-1] == '"':
        program = program[1:-1]  # a path with spaces is often quoted
    if any(char in program for char in "\r\n\x00"):
        raise ValueError("The configured program path must be a single line.")
    if os.name == "nt" and program.count(":") > 1:
        raise ValueError(f"The configured program names a stream, not a file: {program!r}")
    rooted = program[:1].isalpha() and program[1:3] in (":\\", ":/") if os.name == "nt" else os.path.isabs(program)
    if not rooted or program.startswith(("\\\\", "//")):
        raise ValueError(f"The configured program must be an absolute local path: {program!r}")
    if not os.path.isfile(program):
        raise ValueError(f"The configured program was not found: {program!r}")
    if os.name == "nt":
        if not _is_windows_executable(program):
            raise ValueError(f"The configured program is not a Windows executable: {program!r}. A wrapper must be an executable file, not a script.")
    elif not os.access(program, os.X_OK):
        raise ValueError(f"The configured program is not executable: {program!r}")
    if not arguments or not arguments[0].startswith("--"):
        raise ValueError("The first argument must be a fixed option from the model catalogue.")
    known_paths = dict(paths or {})
    argv = [program]
    generated: set[str] = set()
    literals = set()
    for item in arguments:
        if item.startswith("{") and item.endswith("}"):
            name = item[1:-1]
            if name in known_paths:
                value = os.path.abspath(known_paths[name])
            elif name in fields:
                value = _value_file(work_dir, name, fields[name])
            else:
                raise ValueError(f"Unknown argument field: {item}")
            generated.add(value)
            argv.append(value)
        else:
            literals.add(item)
            argv.append(item)
    for value in generated:
        if not os.path.isabs(value) or not os.path.exists(os.path.dirname(value)):
            raise ValueError(f"A generated argument is not an existing local path: {value!r}")
    for argument in argv[1:]:
        if argument not in literals and argument not in generated:
            raise ValueError(f"Unexpected argument: {argument!r}")
    for argument in argv:
        _assert_safe_argument(argument)
    if os.name == "nt":
        creationflags = sp.CREATE_NEW_PROCESS_GROUP | _CREATE_SUSPENDED
        if os.environ.get("PAWMUSIC_STUDIO_CHILD") == "1":
            creationflags = creationflags | sp.CREATE_NO_WINDOW
        flags = {"creationflags": creationflags}
    else:
        flags = {"start_new_session": True}
    # No pipes: a program started by the wrapper must not be able to hold this call open.
    process = _open_child(argv, stdin=sp.DEVNULL, stdout=sp.DEVNULL, stderr=sp.DEVNULL, **flags)
    job = None
    if os.name == "nt":
        # Suspended until it is in the job, so nothing it starts can be left outside.
        job = _start_in_job(process)
    if os.name != "nt":
        _RUNNING.add(process.pid)
    try:
        code = process.wait(timeout=timeout)
    except sp.TimeoutExpired as exc:
        status = _kill_tree(process, job)
        job = None
        raise ValueError(_stopped_message(timeout, status)) from exc
    except BaseException:
        _kill_tree(process, job)
        job = None
        raise
    else:
        if os.name != "nt":
            _stop_group(process.pid)
    finally:
        # Closing the job removes anything the program left behind, and keeps a
        # long-lived bridge from accumulating handles.
        _RUNNING.discard(process.pid)
        _close_job(job)
    if code:
        raise sp.CalledProcessError(code, argv)


class MoonbeamEngine(EngineAdapter):
    arguments = ("--prompt-file", "{prompt}", "--bpm-file", "{bpm}", "--output", "{output}")
    spec = EngineSpec(
        name="moonbeam",
        roles=("midi_generate",),
        license="Apache-2.0",
        commercial_ok="yes",
        license_note="Moonbeam multi-track MIDI foundation model (Apache-2.0)",
        default_vram_gb=12.0,
    )

    def load(self, cache_dir: Path, device: str = "cuda") -> None:
        self._cache_dir = Path(cache_dir)
        self._device = device
        self._loaded = True

    def run(
        self,
        role: str,
        params: dict[str, Any],
        upload_paths: list[Path],
        output_dir: Path,
    ) -> list[dict[str, Any]]:
        if role != "midi_generate":
            raise ValueError(f"Unsupported role '{role}' for moonbeam")
        cmd_tpl = os.environ.get("PAWMUSIC_MOONBEAM_CMD", "").strip()
        if not cmd_tpl:
            raise RuntimeError(
                "Moonbeam runtime CLI is not configured on this worker (set PAWMUSIC_MOONBEAM_CMD)."
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        out_mid = output_dir / "moonbeam.mid"
        prompt = str(params.get("prompt", ""))
        _run_program(cmd_tpl, self.arguments, output_dir, paths={"output": str(out_mid)}, prompt=prompt, bpm=params.get("bpm", 120))
        return [{"path": out_mid, "kind": "midi", "metadata": {"engine": "moonbeam"}}]


class NotaGenEngine(EngineAdapter):
    arguments = ("--prompt-file", "{prompt}", "--output", "{output}")
    spec = EngineSpec(
        name="notagen",
        roles=("midi_generate",),
        license="MIT",
        commercial_ok="yes",
        license_note="NotaGen symbolic orchestral/chamber generator (MIT)",
        default_vram_gb=10.0,
    )

    def load(self, cache_dir: Path, device: str = "cuda") -> None:
        self._cache_dir = Path(cache_dir)
        self._device = device
        self._loaded = True

    def run(
        self,
        role: str,
        params: dict[str, Any],
        upload_paths: list[Path],
        output_dir: Path,
    ) -> list[dict[str, Any]]:
        if role != "midi_generate":
            raise ValueError(f"Unsupported role '{role}' for notagen")
        cmd_tpl = os.environ.get("PAWMUSIC_NOTAGEN_CMD", "").strip()
        if not cmd_tpl:
            raise RuntimeError(
                "NotaGen runtime CLI is not configured on this worker (set PAWMUSIC_NOTAGEN_CMD)."
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        out_mid = output_dir / "notagen.mid"
        prompt = str(params.get("prompt", ""))
        _run_program(cmd_tpl, self.arguments, output_dir, paths={"output": str(out_mid)}, prompt=prompt)
        return [{"path": out_mid, "kind": "midi", "metadata": {"engine": "notagen"}}]


class AceMusicFlashEngine(EngineAdapter):
    arguments = ("--prompt-file", "{prompt}", "--output", "{output}")
    spec = EngineSpec(
        name="ace-music-v1-flash",
        roles=("generate", "draft_abc"),
        license="ACE-Community-500K",
        commercial_ok="conditional",
        license_note="Commercial allowed under USD $500k/year revenue; code Apache-2.0",
        default_vram_gb=8.0,
    )

    def run(
        self,
        role: str,
        params: dict[str, Any],
        upload_paths: list[Path],
        output_dir: Path,
    ) -> list[dict[str, Any]]:
        if role not in ("generate", "draft_abc"):
            raise ValueError(f"Unsupported role '{role}' for ace-music-v1-flash")
        cmd_tpl = os.environ.get("PAWMUSIC_ACE_FLASH_CMD", "").strip()
        if not cmd_tpl:
            raise RuntimeError(
                "ACE Music v1 Flash runtime CLI is not configured on this worker (set PAWMUSIC_ACE_FLASH_CMD)."
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / ("ace_flash.abc" if role == "draft_abc" else "ace_flash.wav")
        prompt = str(params.get("prompt", ""))
        _run_program(cmd_tpl, self.arguments, output_dir, paths={"output": str(out_path)}, prompt=prompt)
        kind = "abc" if role == "draft_abc" else "audio"
        return [{"path": out_path, "kind": kind, "metadata": {"engine": "ace-music-v1-flash"}}]


class StableAudioOpenEngine(EngineAdapter):
    arguments = ("--prompt-file", "{prompt}", "--output", "{output}")
    spec = EngineSpec(
        name="stable-audio-open",
        roles=("generate",),
        license="Stability-Community-1M",
        commercial_ok="conditional",
        license_note="Commercial allowed under USD $1M/year revenue",
        default_vram_gb=8.0,
    )

    def run(
        self,
        role: str,
        params: dict[str, Any],
        upload_paths: list[Path],
        output_dir: Path,
    ) -> list[dict[str, Any]]:
        if role != "generate":
            raise ValueError(f"Unsupported role '{role}' for stable-audio-open")
        cmd_tpl = os.environ.get("PAWMUSIC_STABLE_AUDIO_CMD", "").strip()
        if not cmd_tpl:
            raise RuntimeError(
                "Stable Audio Open runtime CLI is not configured on this worker (set PAWMUSIC_STABLE_AUDIO_CMD)."
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        out_wav = output_dir / "stable_audio_open.wav"
        prompt = str(params.get("prompt", ""))
        _run_program(cmd_tpl, self.arguments, output_dir, paths={"output": str(out_wav)}, prompt=prompt)
        return [{"path": out_wav, "kind": "audio", "metadata": {"engine": "stable-audio-open"}}]


class Yue2Engine(EngineAdapter):
    spec = EngineSpec(
        name="yue2-3b",
        roles=("generate",),
        license="CC-BY-NC-4.0",
        commercial_ok="no",
        license_note="Non-commercial weights (CC BY-NC 4.0) — blocked for commercial games",
        default_vram_gb=24.0,
    )

    def run(
        self,
        role: str,
        params: dict[str, Any],
        upload_paths: list[Path],
        output_dir: Path,
    ) -> list[dict[str, Any]]:
        raise PermissionError("YuE2-3B is non-commercial (CC BY-NC 4.0) and disabled by default.")


class StubTestEngine(EngineAdapter):
    """Deterministic DSP/MIDI engine used only when --enable-test-engine is passed."""

    spec = EngineSpec(
        name="test-stub",
        roles=("lego", "repaint", "generate", "transcribe", "midi_generate"),
        license="MIT",
        commercial_ok="yes",
        license_note="Deterministic local verification stub",
        default_vram_gb=0.0,
        track_classes=ACESTEP_TRACK_CLASSES,
    )

    def run(
        self,
        role: str,
        params: dict[str, Any],
        upload_paths: list[Path],
        output_dir: Path,
    ) -> list[dict[str, Any]]:
        import mido
        import numpy as np
        import soundfile as sf

        output_dir.mkdir(parents=True, exist_ok=True)
        sr = 48000

        if role == "lego":
            if not upload_paths:
                raise ValueError("lego requires source audio upload")
            track_name = params.get("track_name") or params.get("instrument")
            if track_name not in ACESTEP_TRACK_CLASSES:
                raise ValueError(f"Invalid track_name {track_name!r}")
            src, in_sr = sf.read(str(upload_paths[0]), always_2d=True, dtype="float32")
            n_frames = len(src)
            u = np.arange(n_frames, dtype=np.float32) / in_sr
            freq_map = {
                "drums": 90.0,
                "bass": 110.0,
                "guitar": 330.0,
                "strings": 440.0,
                "keyboard": 523.25,
                "synth": 261.63,
            }
            freq = freq_map.get(track_name, 392.0)
            env = (0.5 + 0.5 * np.sin(2.0 * math.pi * 2.0 * u)) * 0.25
            left = np.sin(2.0 * math.pi * freq * u) * env
            right = np.sin(2.0 * math.pi * (freq * 1.003) * u) * env
            out = np.stack([left, right], axis=1).astype(np.float32)
            out_wav = output_dir / f"lego_{track_name}.wav"
            sf.write(str(out_wav), out, in_sr, subtype="FLOAT")
            return [
                {
                    "path": out_wav,
                    "kind": "audio",
                    "metadata": {"track_name": track_name, "frames": n_frames, "sample_rate": in_sr},
                }
            ]

        if role == "repaint":
            if not upload_paths:
                raise ValueError("repaint requires source audio upload")
            src, in_sr = sf.read(str(upload_paths[0]), always_2d=True, dtype="float32")
            s_s = float(params.get("repainting_start", params.get("start_s", 0.0)))
            e_s = float(params.get("repainting_end", params.get("end_s", -1.0)))
            i0 = max(0, min(len(src), int(round(s_s * in_sr))))
            i1 = len(src) if e_s < 0 else max(i0, min(len(src), int(round(e_s * in_sr))))
            out = src.copy()
            span = i1 - i0
            if span > 0:
                u = np.arange(span, dtype=np.float32) / in_sr
                tone = 0.22 * np.sin(2.0 * math.pi * 587.33 * u)
                out[i0:i1] = np.stack([tone, tone], axis=1)
            out_wav = output_dir / "repainted.wav"
            sf.write(str(out_wav), out, in_sr, subtype="FLOAT")
            return [
                {
                    "path": out_wav,
                    "kind": "audio",
                    "metadata": {"repaint_start_s": s_s, "repaint_end_s": e_s},
                }
            ]

        if role == "generate":
            dur = float(params.get("duration", 4.0))
            n_frames = max(1, int(round(dur * sr)))
            u = np.arange(n_frames, dtype=np.float32) / sr
            sig = 0.2 * np.sin(2.0 * math.pi * 220.0 * u) + 0.1 * np.sin(2.0 * math.pi * 330.0 * u)
            out = np.stack([sig, sig], axis=1).astype(np.float32)
            out_wav = output_dir / "generated.wav"
            sf.write(str(out_wav), out, sr, subtype="FLOAT")
            return [{"path": out_wav, "kind": "audio", "metadata": {"duration": dur}}]

        if role == "transcribe":
            out_mid = output_dir / "transcribed.mid"
            mid = mido.MidiFile(type=0, ticks_per_beat=480)
            tr = mido.MidiTrack()
            mid.tracks.append(tr)
            tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
            for pitch in (69, 72, 76):
                tr.append(mido.Message("note_on", note=pitch, velocity=88, time=0))
                tr.append(mido.Message("note_off", note=pitch, velocity=0, time=480))
            tr.append(mido.MetaMessage("end_of_track", time=0))
            mid.save(str(out_mid))
            return [{"path": out_mid, "kind": "midi", "metadata": {"note_count": 3}}]

        if role == "midi_generate":
            out_mid = output_dir / "generated_multitrack.mid"
            mid = mido.MidiFile(type=1, ticks_per_beat=480)
            for ch, pitches in ((0, [60, 64, 67, 72]), (1, [48, 48, 43, 45])):
                tr = mido.MidiTrack()
                mid.tracks.append(tr)
                if ch == 0:
                    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(float(params.get("bpm", 120))), time=0))
                for p in pitches:
                    tr.append(mido.Message("note_on", channel=ch, note=p, velocity=84, time=0))
                    tr.append(mido.Message("note_off", channel=ch, note=p, velocity=0, time=480))
                tr.append(mido.MetaMessage("end_of_track", time=0))
            mid.save(str(out_mid))
            return [{"path": out_mid, "kind": "midi", "metadata": {"tracks": 2}}]

        raise ValueError(f"Unsupported stub role: {role}")
