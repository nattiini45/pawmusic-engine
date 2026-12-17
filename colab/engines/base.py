"""Base classes, license policy enforcement, and Drive-to-NVMe weight sync."""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ACESTEP_TRACK_CLASSES: tuple[str, ...] = (
    "vocals",
    "backing_vocals",
    "drums",
    "bass",
    "guitar",
    "keyboard",
    "percussion",
    "strings",
    "synth",
    "brass",
    "woodwinds",
    "fx",
)

VALID_POLICIES = ("commercial", "conditional", "all")


@dataclass(frozen=True)
class EngineSpec:
    name: str
    roles: tuple[str, ...]
    license: str
    commercial_ok: str  # "yes" | "conditional" | "no"
    license_note: str
    default_vram_gb: float
    track_classes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self, loaded: bool = False) -> dict[str, Any]:
        return {
            "name": self.name,
            "roles": list(self.roles),
            "license": self.license,
            "commercial_ok": self.commercial_ok,
            "license_note": self.license_note,
            "default_vram_gb": self.default_vram_gb,
            "track_classes": list(self.track_classes),
            "loaded": loaded,
        }


def check_license_policy(
    spec: EngineSpec,
    policy: str = "commercial",
    allow_conditional: bool = False,
    allow_noncommercial: bool = False,
) -> None:
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unknown policy '{policy}'; expected one of {VALID_POLICIES}")
    if spec.commercial_ok == "yes":
        return
    if spec.commercial_ok == "conditional":
        if policy in ("conditional", "all") or allow_conditional or allow_noncommercial:
            return
        raise PermissionError(
            f"Engine '{spec.name}' uses conditional license '{spec.license}' ({spec.license_note}). "
            "Blocked under strict commercial policy; pass allow_conditional=true to opt in."
        )
    if spec.commercial_ok == "no":
        if policy == "all" or allow_noncommercial:
            return
        raise PermissionError(
            f"Engine '{spec.name}' uses non-commercial license '{spec.license}' ({spec.license_note}). "
            "Blocked for commercial game music; pass allow_noncommercial=true to opt in for private research."
        )
    raise ValueError(f"Invalid commercial_ok value: {spec.commercial_ok}")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_weights_to_nvme(drive_dir: Path, nvme_dir: Path) -> list[str]:
    """Copy missing or changed weight files from Google Drive into local Colab NVMe."""
    drive_dir = Path(drive_dir)
    nvme_dir = Path(nvme_dir)
    if not drive_dir.is_dir():
        return []
    nvme_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for src in sorted(drive_dir.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(drive_dir)
        dst = nvme_dir / rel
        if dst.is_file():
            s_stat, d_stat = src.stat(), dst.stat()
            if s_stat.st_size == d_stat.st_size and int(s_stat.st_mtime) <= int(d_stat.st_mtime):
                continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(rel.as_posix())
    return copied


sync_weights = sync_weights_to_nvme


class EngineAdapter(ABC):
    spec: EngineSpec

    def __init__(self) -> None:
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, cache_dir: Path, device: str = "cuda") -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    @abstractmethod
    def run(
        self,
        role: str,
        params: dict[str, Any],
        upload_paths: list[Path],
        output_dir: Path,
    ) -> list[dict[str, Any]]:
        """Execute a job role on this engine and return artifact descriptors."""
