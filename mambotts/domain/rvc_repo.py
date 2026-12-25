"""RVC voice-conversion model repository (pure stdlib domain module).

Discovers RVC ``.pth`` (and optional ``.index``) weights under ``rvc_models/``:
- Subfolders ``rvc_models/<character>/``: picks the first ``*.pth`` and optional ``*.index``.
- Loose ``rvc_models/<name>.pth`` files: also discovered directly (with optional matching
  ``<name>.index``) so dropping a single ``.pth`` file works immediately.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from .. import PROJECT_ROOT

__all__ = ["RvcModelPreset", "RvcModelRepository"]


@dataclass
class RvcModelPreset:
    """One discoverable RVC voice conversion model."""

    id: str
    name: str
    pth_path: str
    index_path: str = ""

    @property
    def display_name(self) -> str:
        return self.name or self.id


def _first_with_ext(folder: str, files: list[str], ext: str) -> str:
    for name in files:
        if os.path.splitext(name)[1].lower() == ext:
            return os.path.abspath(os.path.join(folder, name))
    return ""


class RvcModelRepository:
    """Scans ``rvc_models/`` for RVC ``.pth`` + optional ``.index`` weights."""

    def __init__(self, project_dir: str = PROJECT_ROOT):
        self.project_dir = os.path.abspath(project_dir)
        self.models_dir = os.path.abspath(os.path.join(self.project_dir, "rvc_models"))
        self._presets: list[RvcModelPreset] = []

    def scan(self) -> list[RvcModelPreset]:
        presets: list[RvcModelPreset] = []
        if not os.path.isdir(self.models_dir):
            self._presets = presets
            return []

        try:
            names = sorted(os.listdir(self.models_dir))
        except OSError:
            self._presets = presets
            return []

        # 1. Subdirectories: rvc_models/<character>/
        for name in names:
            if name.startswith("."):
                continue
            full = os.path.join(self.models_dir, name)
            if not os.path.isdir(full):
                continue
            try:
                files = sorted(
                    f for f in os.listdir(full) if os.path.isfile(os.path.join(full, f))
                )
            except OSError:
                continue
            pth = _first_with_ext(full, files, ".pth")
            if not pth:
                continue
            idx = _first_with_ext(full, files, ".index")
            presets.append(
                RvcModelPreset(
                    id=f"dir:{name}",
                    name=name,
                    pth_path=pth,
                    index_path=idx,
                )
            )

        # 2. Loose .pth files directly under rvc_models/
        for name in names:
            if name.startswith("."):
                continue
            full = os.path.join(self.models_dir, name)
            if not os.path.isfile(full):
                continue
            stem, ext = os.path.splitext(name)
            if ext.lower() != ".pth":
                continue
            idx_cand = os.path.join(self.models_dir, f"{stem}.index")
            presets.append(
                RvcModelPreset(
                    id=f"file:{stem}",
                    name=stem,
                    pth_path=os.path.abspath(full),
                    index_path=os.path.abspath(idx_cand) if os.path.isfile(idx_cand) else "",
                )
            )

        self._presets = presets
        return list(presets)

    def get(self, query: str = "") -> RvcModelPreset | None:
        presets = self.scan()
        if not presets:
            return None
        q = (query or "").strip()
        if not q:
            return presets[0]
        q_low = q.lower()
        for preset in presets:
            if preset.id == q or preset.name == q:
                return preset
        for preset in presets:
            if preset.id.lower() == q_low or preset.name.lower() == q_low:
                return preset
        return presets[0]
