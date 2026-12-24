"""Voice registry supporting built-in default, fine-tuned folders, and zero-shot ref folders.

Discovery rules under ``models/``:
1. Legacy flat layout in ``models/`` (``manbo-e10.ckpt``, ``manbo_e8_s168.pth``,
   ``refer.wav``, optional ``refer.txt``) is exposed as ``mambo:default``.
2. Immediate subdirectories ``models/<character_name>/`` are auto-discovered
   without requiring fixed file names:
   - Fine-tuned mode: contains ``*.ckpt`` + ``*.pth`` + reference audio
     (prefer ``refer.*`` or first ``.wav`` / ``.mp3`` / ``.flac`` / ``.ogg``).
   - Zero-shot reference-audio mode: contains reference audio only (no ``.ckpt`` / ``.pth``),
     automatically paired with the bundled GPT-SoVITS pretrained base weights
     (preferring v5 turbo -> v2ProPlus -> v2final).
   - Reference transcript: prefer ``refer.txt``, then audio-stem ``.txt``, then sole ``.txt``
     (non-empty UTF-8; falls back to ``DEFAULT_REF_TEXT`` so the engine never skips ref audio).
"""

from __future__ import annotations

import os

from .. import PROJECT_ROOT
from .models import DEFAULT_REF_TEXT, GPT_MODEL, REF_WAV, SOVITS_MODEL, VoicePreset

_BUILTIN_ID = "mambo:default"
_AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg")
REQUIRED_MODEL_FILES = (REF_WAV, GPT_MODEL, SOVITS_MODEL)

__all__ = [
    "REQUIRED_MODEL_FILES",
    "VoiceRepository",
    "builtin_ref_text",
    "check_models_ready",
]


def _read_non_empty_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            text = fh.read().strip()
        return text
    except OSError:
        return ""


def builtin_ref_text(models_dir: str) -> str:
    """Transcript for the built-in default voice.

    ``models/refer.txt`` (non-empty) wins so swapping the reference audio
    only requires touching the two files in models/; fall back to the
    compiled-in DEFAULT_REF_TEXT otherwise. An empty file must NOT be
    used (an empty ref_text makes the engine skip the reference audio
    entirely, silently producing the wrong voice).
    """
    text = _read_non_empty_text(os.path.join(models_dir, "refer.txt"))
    return text or DEFAULT_REF_TEXT


def _pick_first_by_ext(files: list[str], exts: tuple[str, ...]) -> str:
    for name in files:
        if os.path.splitext(name)[1].lower() in exts:
            return name
    return ""


def _find_pretrained_base_weights(project_dir: str) -> tuple[str, str]:
    """Locate bundled GPT-SoVITS pretrained (gpt, sovits) base weights for zero-shot cloning."""
    base = os.path.join(os.path.abspath(project_dir), "GPT-SoVITS", "GPT_SoVITS", "pretrained_models")
    candidates = (
        (
            os.path.join(base, "s1v3.ckpt"),
            os.path.join(base, "gsv-v5-pretrained", "s2Gv5turbo.pth"),
        ),
        (
            os.path.join(base, "s1v3.ckpt"),
            os.path.join(base, "v2Pro", "s2Gv2ProPlus.pth"),
        ),
        (
            os.path.join(base, "gsv-v2final-pretrained", "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"),
            os.path.join(base, "gsv-v2final-pretrained", "s2G2333k.pth"),
        ),
    )
    for gpt, sovits in candidates:
        if os.path.isfile(gpt) and os.path.isfile(sovits):
            return os.path.abspath(gpt), os.path.abspath(sovits)
    return "", ""


def _scan_voice_folder(
    folder_path: str,
    folder_name: str,
    pretrained_pair: tuple[str, str] = ("", ""),
) -> VoicePreset | None:
    """Auto-detect fine-tuned or zero-shot GPT-SoVITS voice files inside ``models/<folder_name>/``."""
    try:
        entries = sorted(
            name
            for name in os.listdir(folder_path)
            if os.path.isfile(os.path.join(folder_path, name))
        )
    except OSError:
        return None

    gpt_name = _pick_first_by_ext(entries, (".ckpt",))
    sovits_name = _pick_first_by_ext(entries, (".pth",))

    ref_name = ""
    for name in entries:
        stem, ext = os.path.splitext(name)
        if stem.lower() == "refer" and ext.lower() in _AUDIO_EXTS:
            ref_name = name
            break
    if not ref_name:
        ref_name = _pick_first_by_ext(entries, _AUDIO_EXTS)

    if not ref_name:
        return None

    zero_shot = False
    if gpt_name and sovits_name:
        gpt_path = os.path.abspath(os.path.join(folder_path, gpt_name))
        sovits_path = os.path.abspath(os.path.join(folder_path, sovits_name))
    elif not gpt_name and not sovits_name and pretrained_pair[0] and pretrained_pair[1]:
        gpt_path, sovits_path = pretrained_pair
        zero_shot = True
    else:
        return None

    ref_stem = os.path.splitext(ref_name)[0]
    txt_candidates = [
        os.path.join(folder_path, "refer.txt"),
        os.path.join(folder_path, f"{ref_stem}.txt"),
    ]
    txt_files = [n for n in entries if os.path.splitext(n)[1].lower() == ".txt"]
    if len(txt_files) == 1:
        txt_candidates.append(os.path.join(folder_path, txt_files[0]))

    ref_text = ""
    for cand in txt_candidates:
        ref_text = _read_non_empty_text(cand)
        if ref_text:
            break
    if not ref_text:
        ref_text = DEFAULT_REF_TEXT

    return VoicePreset(
        id=f"custom:{folder_name}",
        character=folder_name,
        emotion="default",
        ref_wav=os.path.abspath(os.path.join(folder_path, ref_name)),
        ref_text=ref_text,
        ref_lang="zh",
        gpt_model=gpt_path,
        sovits_model=sovits_path,
        zero_shot=zero_shot,
    )


def _has_builtin_files(models_dir: str) -> bool:
    return all(
        os.path.isfile(os.path.join(models_dir, name))
        for name in REQUIRED_MODEL_FILES
    )


def check_models_ready(project_dir: str = PROJECT_ROOT) -> tuple[bool, list[str]]:
    """Return ``(ready, missing)`` for voice models under ``models/``."""
    models_dir = os.path.join(os.path.abspath(project_dir), "models")
    missing = [
        name
        for name in REQUIRED_MODEL_FILES
        if not os.path.isfile(os.path.join(models_dir, name))
    ]
    if not missing:
        return True, []
    repo = VoiceRepository(project_dir)
    if any(p.id != _BUILTIN_ID for p in repo.scan()):
        return True, []
    return False, missing


class VoiceRepository:
    """Discovers the built-in default voice plus any ``models/<character>/`` presets."""

    def __init__(self, project_dir: str = PROJECT_ROOT):
        self.project_dir = os.path.abspath(project_dir)
        self.models_dir = os.path.abspath(os.path.join(self.project_dir, "models"))
        self._presets: list[VoicePreset] = []
        self._preset = self._build_builtin_preset()
        self.scan()

    # ------------------------------------------------------------------
    # Preset discovery
    # ------------------------------------------------------------------

    def _build_builtin_preset(self) -> VoicePreset:
        return VoicePreset(
            id=_BUILTIN_ID,
            character="mambo",
            emotion="default",
            ref_wav=os.path.abspath(os.path.join(self.models_dir, REF_WAV)),
            ref_text=builtin_ref_text(self.models_dir),
            ref_lang="zh",
            gpt_model=os.path.abspath(os.path.join(self.models_dir, GPT_MODEL)),
            sovits_model=os.path.abspath(os.path.join(self.models_dir, SOVITS_MODEL)),
        )

    def scan(self) -> list[VoicePreset]:
        """Scan ``models/`` for the built-in voice and ``models/<character>/`` folders."""
        self._preset = self._build_builtin_preset()
        presets: list[VoicePreset] = []
        has_builtin = _has_builtin_files(self.models_dir)
        if has_builtin:
            presets.append(self._preset)

        pretrained_pair = _find_pretrained_base_weights(self.project_dir)
        if os.path.isdir(self.models_dir):
            try:
                subdirs = sorted(
                    name
                    for name in os.listdir(self.models_dir)
                    if not name.startswith(".")
                    and os.path.isdir(os.path.join(self.models_dir, name))
                )
            except OSError:
                subdirs = []
            for name in subdirs:
                preset = _scan_voice_folder(
                    os.path.join(self.models_dir, name),
                    name,
                    pretrained_pair=pretrained_pair,
                )
                if preset is not None:
                    presets.append(preset)

        if not presets:
            presets.append(self._preset)
        self._presets = presets
        return list(self._presets)

    def get(self, query: str = "") -> VoicePreset:
        """Resolve ``query`` by id or character name; fall back cleanly to default."""
        presets = self.scan()
        q = (query or "").strip()
        if not q or q == _BUILTIN_ID:
            for preset in presets:
                if preset.id == _BUILTIN_ID:
                    return preset
            return presets[0]

        q_lower = q.lower()
        for preset in presets:
            if preset.id == q or preset.character == q or preset.display_name == q:
                return preset
        for preset in presets:
            if (
                preset.id.lower() == q_lower
                or preset.character.lower() == q_lower
                or preset.display_name.lower() == q_lower
            ):
                return preset
        return presets[0]
