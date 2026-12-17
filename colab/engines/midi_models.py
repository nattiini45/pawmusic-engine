"""Symbolic MIDI generators, conditional audio engines, non-commercial gate, and local test stub."""

from __future__ import annotations

import math
import os
import shlex
import subprocess as sp
from pathlib import Path
from typing import Any

from .base import ACESTEP_TRACK_CLASSES, EngineAdapter, EngineSpec


def _run_template(template: str, **fields: Any) -> None:
    # Split the configured command first, so prompts and filenames remain data.
    argv = [arg.format(**fields) for arg in shlex.split(template)]
    sp.run(argv, check=True)


class MoonbeamEngine(EngineAdapter):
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
        _run_template(cmd_tpl, output=str(out_mid), prompt=prompt, bpm=params.get("bpm", 120))
        return [{"path": out_mid, "kind": "midi", "metadata": {"engine": "moonbeam"}}]


class NotaGenEngine(EngineAdapter):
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
        _run_template(cmd_tpl, output=str(out_mid), prompt=prompt)
        return [{"path": out_mid, "kind": "midi", "metadata": {"engine": "notagen"}}]


class AceMusicFlashEngine(EngineAdapter):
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
        _run_template(cmd_tpl, output=str(out_path), prompt=prompt)
        kind = "abc" if role == "draft_abc" else "audio"
        return [{"path": out_path, "kind": kind, "metadata": {"engine": "ace-music-v1-flash"}}]


class StableAudioOpenEngine(EngineAdapter):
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
        _run_template(cmd_tpl, output=str(out_wav), prompt=prompt)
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
