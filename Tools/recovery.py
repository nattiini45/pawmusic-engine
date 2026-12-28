"""Recover editable sources from a local recording using an offline Spleeter install."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess as sp
from child_process import open_child, run_child
import tempfile

import numpy as np
import soundfile as sf

import project
import recordings
import resampling
import versions
from spleeter_local import PARTS, RATE
from vst_host import _terminate_process_tree


def configuration():
    python = Path(os.environ.get("PAWMUSIC_SPLEETER_PYTHON", ""))
    model = Path(os.environ.get("PAWMUSIC_SPLEETER_MODEL", ""))
    if not python.is_absolute() or not python.is_file():
        raise ValueError("Set PAWMUSIC_SPLEETER_PYTHON to the Python executable in your Spleeter environment.")
    if not model.is_absolute() or not (model / "checkpoint").is_file() or not (
            list(model.glob("*.index")) and list(model.glob("*.data-*"))):
        raise ValueError("Set PAWMUSIC_SPLEETER_MODEL to your local 5stems checkpoint folder. No files were downloaded.")
    return python, model


def _run(python, model, source, output):
    command = [str(python), "-I", "-B", str(Path(__file__).with_name("spleeter_local.py")),
               str(source), str(model), str(output)]
    with open_child(command, cwd=output, stdout=sp.DEVNULL, stderr=sp.PIPE, text=True,
                  encoding="utf-8", errors="replace", start_new_session=os.name != "nt") as child:
        try:
            _, error = child.communicate(timeout=1500)
        except sp.TimeoutExpired:
            _terminate_process_tree(child)
            raise RuntimeError("Local separation exceeded 25 minutes.") from None
        if child.returncode:
            raise RuntimeError(f"Spleeter failed. Check your local installation. {error[-600:]}")


def _decode(source, destination, rate):
    if rate == 48000:
        try:
            resampling.decode_48k(source, destination, 2, before_input=("-protocol_whitelist", "file"),
                                  select=("-map", "0:a:0"), timeout=180)
        except RuntimeError as exc:
            raise ValueError("Could not decode the local recording. " + str(exc)) from None
        return _check_decoded(destination)
    result = run_child(["ffmpeg", "-nostdin", "-v", "error", "-n", "-protocol_whitelist", "file",
                     "-i", str(source), "-map", "0:a:0", "-ar", str(rate), "-ac", "2",
                     "-c:a", "pcm_f32le", str(destination)], capture_output=True, timeout=180)
    if result.returncode:
        raise ValueError("Could not decode the local recording. " + result.stderr.decode(errors="replace")[-300:])
    return _check_decoded(destination)


def _check_decoded(destination):
    info = sf.info(destination)
    if not info.frames or any(not np.isfinite(block).all() for block in sf.blocks(destination, blocksize=65536)):
        raise ValueError("The recording contains no usable audio.")
    return info.frames


def _import_part(path, target, expected, length):
    info = sf.info(path)
    if info.samplerate != RATE or info.channels != 2 or info.frames != expected or info.subtype != "PCM_32":
        raise ValueError(f"Invalid or incomplete stem {path.stem}. No song was created.")
    audio, _ = sf.read(path, dtype="float32")
    converted = resampling.to_48k(audio * 4, RATE)
    if abs(len(converted) - length) > 2 or not np.isfinite(converted).all():
        raise ValueError("The separated tracks do not match the recording length.")
    if len(converted) < length:
        converted = np.pad(converted, ((0, length - len(converted)), (0, 0)))
    sf.write(target, converted[:length], 48000, subtype="FLOAT")


def recover(source: Path, destination: Path, bpm: float = 120) -> dict:
    src = source.resolve(strict=True)
    if not src.is_file() or src.suffix.lower() not in {".wav", ".flac", ".mp3", ".m4a", ".aiff", ".aif", ".ogg"}:
        raise ValueError("Choose a local WAV, FLAC, MP3, M4A, AIFF or Ogg recording.")
    if not destination.is_absolute() or destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose an absolute path for a new song folder.")
    dest = project.ensure_outside_repo(destination)
    if not dest.parent.is_dir():
        raise FileNotFoundError("The parent music folder does not exist.")
    if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not 1 <= bpm <= 400:
        raise ValueError("Tempo must be between 1 and 400 BPM.")
    python, model = configuration()
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".paw-recover-") as tmp:
        work = Path(tmp)
        stage = work / "song"
        input_wav = work / "input.wav"
        original = work / "original.wav"
        length = _decode(src, original, 48000)
        expected = _decode(original, input_wav, RATE)
        _run(python, model, input_wav, work)
        bars = max(1, math.ceil(length * bpm / (48000 * 240)))
        song = project.init_song(stage, name=dest.name, bpm=bpm, bars=bars)
        song["master"].update(ceiling_db=None, true_peak_ceiling_dbtp=None, tail_pad_s=0)
        project.save_song(stage, song)
        project.add_track(stage, "original", "stem", recordings.keep(stage, original, "original"))
        first = versions.save(stage, "Original mix")
        if not first.get("audio"):
            raise RuntimeError(first["warning"])
        with project.edit_transaction(stage, "Recover stems"):
            project.remove_track(stage, "original")
            for part in PARTS:
                with recordings.new(stage, part) as made:
                    _import_part(work / (part + ".wav"), made.path, expected, length)
                project.add_track(stage, part, "stem", made.rel, provenance={
                    "origin": "separation", "model": "spleeter:5stems-16kHz",
                    "source_commit": first["commit"], "license": "MIT"})
            song = project.load_song(stage)
            song["recovery"] = {"original": first["commit"]}
            project.save_song(stage, song)
        project.snapshot(stage, "Recovered five stems")
        project._reset_history(stage)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("The destination already exists.")
        stage.rename(dest)
        return {"original": first["commit"], "tracks": list(PARTS), "bars": bars}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--bpm", default=120.0, type=float, help="Tempo for the grid. Does not stretch audio.")
    args = parser.parse_args()
    print(json.dumps(recover(args.source, args.destination.absolute(), args.bpm)))
