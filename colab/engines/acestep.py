"""ACE-Step 1.5 adapter supporting native lego (12 isolated stems), repaint, and generation."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping

from .base import ACESTEP_TRACK_CLASSES, EngineAdapter, EngineSpec

ACESTEP_ROLES = ("lego", "repaint", "generate", "cover", "extract", "complete")

_TASK_INSTRUCTIONS = {
    "text2music": "Fill the audio semantic mask based on the given conditions:",
    "repaint": "Repaint the mask area based on the given conditions:",
    "cover": "Generate audio semantic tokens based on the given conditions:",
    "extract": "Extract the {TRACK_NAME} track from the audio:",
    "extract_default": "Extract the track from the audio:",
    "lego": "Generate the {TRACK_NAME} track based on the audio context:",
    "lego_default": "Generate the track based on the audio context:",
    "complete": "Complete the input track with {TRACK_CLASSES}:",
    "complete_default": "Complete the input track:",
}


def _resolve_instruction(
    task_type: str,
    track_name: str | None = None,
    track_classes: list[str] | tuple[str, ...] | None = None,
) -> str:
    template = _TASK_INSTRUCTIONS.get(task_type, _TASK_INSTRUCTIONS["text2music"])
    if task_type == "complete":
        if track_classes:
            return template.format(TRACK_CLASSES=" | ".join(str(t).upper() for t in track_classes))
        return _TASK_INSTRUCTIONS["complete_default"]
    if "{TRACK_NAME}" in template:
        if track_name:
            return template.format(TRACK_NAME=str(track_name).upper())
        return _TASK_INSTRUCTIONS.get(f"{task_type}_default", template)
    return template


def resolve_pre_ampere_dtype(variant: str, env: Mapping[str, str] | None = None) -> str:
    """Return dtype for pre-Ampere CUDA GPUs lacking native bfloat16."""
    source_env = os.environ if env is None else env
    raw = str(source_env.get("ACESTEP_DTYPE", "")).strip().lower()
    if raw in ("float32", "float16", "bfloat16"):
        return raw
    if variant == "acestep-1.5-base":
        return "float32"
    return "float16"


def _build_spec(variant: str) -> EngineSpec:
    if variant == "acestep-1.5-xl-base":
        return EngineSpec(
            name="acestep-1.5-xl-base",
            roles=ACESTEP_ROLES,
            license="MIT",
            commercial_ok="yes",
            license_note="MIT License (ACE-Step 1.5 4B XL Base)",
            default_vram_gb=18.0,
            track_classes=ACESTEP_TRACK_CLASSES,
        )
    if variant == "acestep-1.5-base":
        return EngineSpec(
            name="acestep-1.5-base",
            roles=ACESTEP_ROLES,
            license="MIT",
            commercial_ok="yes",
            license_note="MIT License (ACE-Step 1.5 2B Base)",
            default_vram_gb=8.0,
            track_classes=ACESTEP_TRACK_CLASSES,
        )
    raise ValueError(f"Unknown ACE-Step variant: {variant}")


def build_generation_payload(
    role: str,
    params: dict[str, Any],
    src_audio_path: Path | None = None,
    config_name: str = "acestep-v15-xl-base",
) -> dict[str, Any]:
    if role not in ACESTEP_ROLES:
        raise ValueError(f"Unsupported ACE-Step role '{role}'; expected {ACESTEP_ROLES}")

    task_type = "text2music" if role == "generate" else role
    track_name = params.get("track_name") or params.get("instrument")
    if role in ("lego", "extract"):
        if not track_name or track_name not in ACESTEP_TRACK_CLASSES:
            raise ValueError(
                f"Role '{role}' requires track_name in {ACESTEP_TRACK_CLASSES}; got {track_name!r}"
            )
    if role in ("lego", "repaint", "cover", "extract", "complete") and src_audio_path is None:
        raise ValueError(f"Role '{role}' requires an uploaded source audio file")

    rep_start = float(params.get("repainting_start", params.get("start_s", 0.0)))
    rep_end = float(params.get("repainting_end", params.get("end_s", -1.0)))
    if role == "repaint" and rep_end >= 0.0 and rep_end <= rep_start:
        raise ValueError(f"Invalid repaint window: start={rep_start}, end={rep_end}")

    payload: dict[str, Any] = {
        "model": config_name,
        "task_type": task_type,
        "instruction": str(
            params.get("instruction")
            or _resolve_instruction(
                task_type,
                track_name=str(track_name) if track_name is not None else None,
                track_classes=params.get("track_classes"),
            )
        ),
        "caption": str(params.get("prompt") or params.get("caption") or ""),
        "lyrics": str(params.get("lyrics", "")),
        "audio_format": "wav",
        "chunk_mask_mode": str(params.get("chunk_mask_mode") or ("explicit" if task_type == "repaint" else "auto")),
        "inference_steps": int(params.get("steps", 50)),
        "guidance_scale": float(params.get("guidance_scale", 7.0)),
        "seed": int(params.get("seed", 42)),
        "use_random_seed": bool(params.get("use_random_seed", False)),
    }
    if params.get("bpm") is not None:
        payload["bpm"] = int(round(float(params["bpm"])))
    if params.get("key") is not None:
        payload["key_scale"] = str(params["key"])
    if params.get("duration") is not None:
        payload["audio_duration"] = float(params["duration"])
    if src_audio_path is not None:
        payload["src_audio_path"] = str(src_audio_path)
    if track_name is not None:
        payload["track_name"] = str(track_name)
    if role in ("lego", "repaint"):
        payload["repainting_start"] = rep_start
        payload["repainting_end"] = rep_end
    return payload


class AceStepEngine(EngineAdapter):
    def __init__(self, variant: str = "acestep-1.5-xl-base") -> None:
        super().__init__()
        self.variant = variant
        self.spec = _build_spec(variant)
        self.config_name = "acestep-v15-xl-base" if variant == "acestep-1.5-xl-base" else "acestep-v15-base"
        self._dit = None
        self._llm = None
        self._cache_dir: Path | None = None
        self._device = "cuda"

    def load(self, cache_dir: Path, device: str = "cuda") -> None:
        self._cache_dir = Path(cache_dir)
        self._device = device
        api_url = os.environ.get("ACESTEP_API_URL", "").strip()
        if api_url:
            with urllib.request.urlopen(f"{api_url.rstrip('/')}/health", timeout=10) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"acestep-api health returned {resp.status}")
            self._loaded = True
            return

        from acestep.handler import AceStepHandler
        from acestep.llm_inference import LLMHandler

        project_root = self._cache_dir / "acestep"
        ckpt_dir = project_root / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(ckpt_dir)

        if self.variant == "acestep-1.5-xl-base":
            xl_dir = ckpt_dir / "acestep-v15-xl-base"
            if not xl_dir.is_dir() or not any(xl_dir.iterdir()):
                try:
                    from huggingface_hub import snapshot_download

                    snapshot_download("ACE-Step/acestep-v15-xl-base", local_dir=str(xl_dir))
                except Exception as exc:
                    print(f"Note: snapshot_download(ACE-Step/acestep-v15-xl-base) deferred to initialize_service: {exc}")

        dit = AceStepHandler()
        dit.initialize_service(
            project_root=str(project_root),
            config_path=self.config_name,
            device=device,
            offload_to_cpu=(self.variant == "acestep-1.5-base"),
        )
        import torch

        if (
            str(device).startswith("cuda")
            and getattr(dit, "dtype", None) == torch.float16
            and resolve_pre_ampere_dtype(self.variant) == "float32"
        ):
            dit.dtype = torch.float32
            if getattr(dit, "model", None) is not None:
                dit.model = dit.model.to(torch.float32)
            if getattr(dit, "silence_latent", None) is not None:
                dit.silence_latent = dit.silence_latent.to(torch.float32)
            if getattr(dit, "vae", None) is not None:
                dit.vae = dit.vae.to(torch.float32)
            if getattr(dit, "text_encoder", None) is not None:
                dit.text_encoder = dit.text_encoder.to(torch.float32)
            dit._get_vae_dtype = lambda _device=None: torch.float32
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        llm = LLMHandler()
        lm_name = "acestep-5Hz-lm-1.7B" if self.variant == "acestep-1.5-xl-base" else "acestep-5Hz-lm-0.6B"
        llm.initialize(
            checkpoint_dir=str(ckpt_dir),
            lm_model_path=lm_name,
            backend="pt",
            device=device,
        )
        self._dit = dit
        self._llm = llm
        self._loaded = True

    def unload(self) -> None:
        self._dit = None
        self._llm = None
        self._loaded = False
        gc.collect()
        if importlib.util.find_spec("torch") is not None:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _run_via_http_api(
        self,
        api_url: str,
        payload: dict[str, Any],
        output_dir: Path,
    ) -> list[dict[str, Any]]:
        base = api_url.rstrip("/")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            f"{base}/release_task",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=30) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
        task_id = rel.get("data", {}).get("task_id") or rel.get("task_id") or rel.get("job_id")
        if not task_id:
            raise RuntimeError(f"Unexpected /release_task response: {rel}")

        audio_path = None
        for _ in range(600):
            q_req = urllib.request.Request(
                f"{base}/query_result",
                data=json.dumps({"task_id_list": [task_id]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(q_req, timeout=30) as resp:
                q_res = json.loads(resp.read().decode("utf-8"))
            items = q_res.get("data") or [q_res]
            item = items[0] if isinstance(items, list) else items
            status = item.get("status")
            if status in (1, "succeeded", "completed"):
                result_obj = item.get("result")
                if isinstance(result_obj, str):
                    result_obj = json.loads(result_obj)
                if isinstance(result_obj, list) and result_obj:
                    audio_path = result_obj[0].get("file") or result_obj[0].get("audio_path")
                elif isinstance(result_obj, dict):
                    audio_path = result_obj.get("file") or result_obj.get("audio_path")
                break
            if status in (2, "failed", "error"):
                raise RuntimeError(f"acestep-api task failed: {item}")
            time.sleep(1.0)
        if not audio_path:
            raise TimeoutError("Timed out waiting for acestep-api result")

        dl_url = f"{base}/v1/audio?path={urllib.parse.quote(str(audio_path))}"
        out_file = output_dir / f"acestep_{payload['task_type']}.wav"
        with opener.open(dl_url, timeout=120) as resp:
            out_file.write_bytes(resp.read())
        return [{"path": out_file, "kind": "audio", "metadata": {"task_type": payload["task_type"]}}]

    def run(
        self,
        role: str,
        params: dict[str, Any],
        upload_paths: list[Path],
        output_dir: Path,
    ) -> list[dict[str, Any]]:
        if not self._loaded:
            raise RuntimeError(f"Engine '{self.spec.name}' is not loaded")
        src_path = upload_paths[0] if upload_paths else None
        payload = build_generation_payload(role, params, src_path, self.config_name)
        output_dir.mkdir(parents=True, exist_ok=True)

        api_url = os.environ.get("ACESTEP_API_URL", "").strip()
        if api_url:
            return self._run_via_http_api(api_url, payload, output_dir)

        from acestep.inference import GenerationConfig, GenerationParams, generate_music

        gen_params = GenerationParams(
            task_type=payload["task_type"],
            instruction=payload["instruction"],
            caption=payload["caption"],
            lyrics=payload["lyrics"],
            instrumental=(not bool(payload["lyrics"].strip())),
            src_audio=str(src_path) if src_path else None,
            repainting_start=payload.get("repainting_start", 0.0),
            repainting_end=payload.get("repainting_end", -1.0),
            chunk_mask_mode=payload.get("chunk_mask_mode", "auto"),
            bpm=payload.get("bpm"),
            keyscale=payload.get("key_scale", ""),
            duration=payload.get("audio_duration", -1.0),
            inference_steps=payload["inference_steps"],
            guidance_scale=payload["guidance_scale"],
            seed=payload["seed"],
        )
        gen_cfg = GenerationConfig(
            batch_size=1,
            use_random_seed=payload["use_random_seed"],
            seeds=[payload["seed"]],
            audio_format="wav",
        )
        res = generate_music(
            self._dit,
            self._llm,
            gen_params,
            gen_cfg,
            save_dir=str(output_dir),
        )
        if not res.success:
            raise RuntimeError(f"ACE-Step failed: {res.error or res.status_message}")
        artifacts: list[dict[str, Any]] = []
        for idx, audio_item in enumerate(res.audios or []):
            p = Path(audio_item["path"])
            dst = output_dir / f"acestep_{payload['task_type']}_{idx}.wav"
            if p.resolve() != dst.resolve():
                shutil.copy2(p, dst)
            artifacts.append(
                {
                    "path": dst,
                    "kind": "audio",
                    "metadata": {
                        "task_type": payload["task_type"],
                        "track_name": payload.get("track_name"),
                        "seed": payload["seed"],
                    },
                }
            )
        if not artifacts:
            raise RuntimeError("ACE-Step returned 0 audio artifacts")
        return artifacts
