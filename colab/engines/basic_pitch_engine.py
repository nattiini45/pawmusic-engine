"""Spotify Basic Pitch (Apache-2.0) audio-to-MIDI transcription adapter."""

from __future__ import annotations

import json
import os
import subprocess as sp
from pathlib import Path
from typing import Any

from .base import EngineAdapter, EngineSpec


def _child_flags() -> int:
    """Worker-side module: the Colab worker ships without Tools/child_process.py, so the
    Studio child policy (no console window on Windows) is applied here instead."""
    if os.name == "nt" and os.environ.get("PAWMUSIC_STUDIO_CHILD") == "1":
        return sp.CREATE_NO_WINDOW
    return 0

_SUBPROCESS_SCRIPT = """
import json, sys
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import Model, predict

src, out_mid, onset_t, frame_t, min_ms = sys.argv[1:6]
model = Model(ICASSP_2022_MODEL_PATH)
_out, midi_data, note_events = predict(
    src,
    model,
    onset_threshold=float(onset_t),
    frame_threshold=float(frame_t),
    minimum_note_length=float(min_ms),
)
midi_data.write(out_mid)
print(json.dumps({"note_count": len(note_events)}))
""".strip()


class BasicPitchEngine(EngineAdapter):
    spec = EngineSpec(
        name="basic-pitch",
        roles=("transcribe",),
        license="Apache-2.0",
        commercial_ok="yes",
        license_note="Spotify Basic Pitch (Apache-2.0)",
        default_vram_gb=1.0,
    )

    def __init__(self) -> None:
        super().__init__()
        self._model = None
        self._py_bin: str | None = None

    def load(self, cache_dir: Path, device: str = "cuda") -> None:
        py_bin = os.environ.get("PAWMUSIC_BASIC_PITCH_PYTHON", "").strip()
        if py_bin:
            if not Path(py_bin).is_file():
                raise FileNotFoundError(f"PAWMUSIC_BASIC_PITCH_PYTHON not found: {py_bin}")
            cp = sp.run(
                [py_bin, "-c", "from basic_pitch.inference import Model, predict"],
                capture_output=True,
                text=True,
                creationflags=_child_flags(),
            )
            if cp.returncode != 0:
                raise RuntimeError(f"basic-pitch import failed (rc={cp.returncode}): {cp.stderr[-800:]}")
            self._py_bin = py_bin
            self._loaded = True
            return

        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model

        self._model = Model(ICASSP_2022_MODEL_PATH)
        self._py_bin = None
        self._loaded = True

    def unload(self) -> None:
        self._model = None
        self._py_bin = None
        self._loaded = False

    def run(
        self,
        role: str,
        params: dict[str, Any],
        upload_paths: list[Path],
        output_dir: Path,
    ) -> list[dict[str, Any]]:
        if not self._loaded:
            raise RuntimeError("basic-pitch engine is not loaded")
        if role != "transcribe":
            raise ValueError(f"Unsupported role '{role}' for basic-pitch")
        if not upload_paths:
            raise ValueError("transcribe requires an uploaded audio file")

        src = upload_paths[0]
        output_dir.mkdir(parents=True, exist_ok=True)
        out_mid = output_dir / "transcribed.mid"
        onset_t = float(params.get("onset_threshold", 0.5))
        frame_t = float(params.get("frame_threshold", 0.3))
        min_ms = float(params.get("min_note_ms", 58.0))

        if self._py_bin:
            cp = sp.run(
                [
                    self._py_bin,
                    "-c",
                    _SUBPROCESS_SCRIPT,
                    str(src),
                    str(out_mid),
                    str(onset_t),
                    str(frame_t),
                    str(min_ms),
                ],
                capture_output=True,
                text=True,
                creationflags=_child_flags(),
            )
            if cp.returncode != 0:
                raise RuntimeError(f"basic-pitch subprocess failed (rc={cp.returncode}): {cp.stderr[-800:]}")
            info = json.loads(cp.stdout.strip().splitlines()[-1])
            note_count = int(info["note_count"])
        else:
            from basic_pitch.inference import predict

            _model_out, midi_data, note_events = predict(
                str(src),
                self._model,
                onset_threshold=onset_t,
                frame_threshold=frame_t,
                minimum_note_length=min_ms,
            )
            midi_data.write(str(out_mid))
            note_count = len(note_events)

        return [
            {
                "path": out_mid,
                "kind": "midi",
                "metadata": {"note_count": note_count},
            }
        ]
