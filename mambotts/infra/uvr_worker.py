"""Standalone subprocess worker for local UVR5 / RoFormer / Ensemble vocal separation.

Executed via ``GPT-SoVITS\\runtime\\python.exe mambotts/infra/uvr_worker.py`` so it
reuses the bundled CUDA PyTorch runtime and UVR5/RoFormer code without importing heavy
ML dependencies into the lightweight GUI process, and releases 100% of VRAM on exit.

Supports:
- 2026.12 Flagship 3-Model Ensemble: BS-RoFormer HyperACE v2 (inst + voc) + Mel-Band Deux
- Mel-Band RoFormer Deux (2026.12 dual-stem direct output, fast & high SDR)
- BS-RoFormer HyperACE v2 Instrumental / Vocals (2026.12)
- Dual-Model Ensemble: BS-RoFormer + Mel-Band Becruily Instrumental
- Single BS-RoFormer / Mel-Band RoFormer / HP5 / HP2 / VR-DeEchoDeReverb
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import typing
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

SEPARATION_MODELS: list[tuple[str, str, str]] = [
    (
        "ensemble_hyperacev2_deux",
        "三模型天花板融合（2026.12 推荐 · HyperACE v2 + Mel-Band Deux）",
        "ensemble",
    ),
    (
        "becruily_deux",
        "Mel-Band Deux（2026.12 双轨直出 · 伴奏 17.55 SDR · 较快）",
        "roformer",
    ),
    (
        "bs_roformer_inst_hyperacev2",
        "BS-RoFormer HyperACE v2 伴奏专精（2026.12 · 频谱质感榜首）",
        "hyperace",
    ),
    (
        "bs_roformer_voc_hyperacev2",
        "BS-RoFormer HyperACE v2 人声专精（2026.12 · 人声 11.40 SDR）",
        "hyperace",
    ),
    (
        "ensemble_bs_mel_becruily",
        "双模型融合（BS-RoFormer ep317 + Mel-Band Becruily）",
        "ensemble",
    ),
    (
        "mel_band_roformer_instrumental_becruily",
        "Mel-Band Becruily 伴奏专精（高频饱满）",
        "roformer",
    ),
    (
        "model_bs_roformer_ep_317_sdr_12.9755",
        "BS-RoFormer ep_317（经典快速人声）",
        "roformer",
    ),
    (
        "HP5_only_main_vocal",
        "HP5（仅提取主唱 · 过滤和声）",
        "vr",
    ),
    (
        "HP2_all_vocals",
        "HP2（提取全部人声含和声）",
        "vr",
    ),
    (
        "VR-DeEchoDeReverb",
        "VR-DeEchoDeReverb（人声去混响 / 去回声）",
        "deecho",
    ),
]


def _emit(event: str, **payload) -> None:
    print(json.dumps({"event": event, **payload}, ensure_ascii=False), flush=True)


def _find_ffmpeg(gsv_dir: str) -> str:
    for root, _dirs, files in os.walk(gsv_dir):
        if "ffmpeg.exe" in files:
            return os.path.join(root, "ffmpeg.exe")
    return "ffmpeg"


def _find_weight_file(project_dir: str, gsv_dir: str, filename: str) -> str:
    """Locate a separation weight in ``uvr_models/`` first, then bundled ``uvr5_weights/``."""
    candidates = (
        os.path.join(os.path.abspath(project_dir), "uvr_models", filename),
        os.path.join(gsv_dir, "tools", "uvr5", "uvr5_weights", filename),
    )
    for path in candidates:
        if os.path.isfile(path):
            return path
    return candidates[0]


def _ensure_stereo_44100(input_path: str, tmp_dir: str, ffmpeg_bin: str) -> str:
    out_wav = os.path.join(tmp_dir, "input_44100_stereo.wav")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            input_path,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "2",
            "-ar",
            "44100",
            out_wav,
        ],
        capture_output=True,
        creationflags=flags,
    )
    if proc.returncode != 0 or not os.path.isfile(out_wav):
        stderr = (proc.stderr or b"").decode("utf-8", errors="ignore")[-400:]
        raise RuntimeError(f"FFmpeg 音频预处理失败：{stderr or '未知错误'}")
    return out_wav


def _pick_newest_audio(directory: str) -> str:
    candidates = [
        p
        for p in glob.glob(os.path.join(directory, "*"))
        if os.path.isfile(p) and os.path.splitext(p)[1].lower() in (".wav", ".flac", ".mp3")
    ]
    if not candidates:
        return ""
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def _load_hyperace_module(project_dir: str, gsv_dir: str):
    """Load ``uvr_models/bs_roformer_hyperacev2.py`` with lightweight shims for
    bundled ``bs_roformer.attend`` and optional ``beartype``."""
    if "mambotts_hyperace_v2" in sys.modules:
        return sys.modules["mambotts_hyperace_v2"]

    if "beartype" not in sys.modules:
        bt = types.ModuleType("beartype")
        bt.beartype = lambda fn: fn  # type: ignore[attr-defined]
        sys.modules["beartype"] = bt
        sys.modules["beartype.typing"] = typing

    import bs_roformer.attend as bundled_attend

    if "models" not in sys.modules:
        sys.modules["models"] = types.ModuleType("models")
    if "models.bs_roformer" not in sys.modules:
        sys.modules["models.bs_roformer"] = types.ModuleType("models.bs_roformer")
    sys.modules["models.bs_roformer.attend"] = bundled_attend

    py_path = _find_weight_file(project_dir, gsv_dir, "bs_roformer_hyperacev2.py")
    if not os.path.isfile(py_path):
        raise FileNotFoundError(f"缺少 HyperACE v2 架构代码：{py_path}")
    spec = importlib.util.spec_from_file_location("mambotts_hyperace_v2", py_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 HyperACE v2 架构代码：{py_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mambotts_hyperace_v2"] = mod
    spec.loader.exec_module(mod)
    return mod


def _demix_track_generic(model, config: dict, mix, device: str, is_half: bool) -> dict:
    """Overlap-add RoFormer inference (supports 1-stem and multi-stem configs)."""
    import numpy as np
    import torch
    import torch.nn as nn

    C = int(config["audio"]["chunk_size"])
    N = max(2, int(config["inference"]["num_overlap"]))
    fade_size = C // 10
    step = int(C // N)
    border = C - step
    batch_size = max(1, int(config["inference"].get("batch_size", 1)))

    length_init = mix.shape[-1]
    if length_init > 2 * border and border > 0:
        mix = nn.functional.pad(mix, (border, border), mode="reflect")

    fadein = torch.linspace(0, 1, fade_size)
    fadeout = torch.linspace(1, 0, fade_size)
    window_start = torch.ones(C)
    window_middle = torch.ones(C)
    window_finish = torch.ones(C)
    window_start[-fade_size:] *= fadeout
    window_finish[:fade_size] *= fadein
    window_middle[-fade_size:] *= fadeout
    window_middle[:fade_size] *= fadein

    target_inst = config["training"].get("target_instrument")
    instruments = config["training"]["instruments"]
    req_shape = (
        (len(instruments),) + tuple(mix.shape)
        if target_inst is None
        else (1,) + tuple(mix.shape)
    )

    with torch.amp.autocast("cuda", enabled=(device == "cuda")):
        with torch.inference_mode():
            result = torch.zeros(req_shape, dtype=torch.float32)
            counter = torch.zeros(req_shape, dtype=torch.float32)
            i = 0
            batch_data = []
            batch_locations = []
            while i < mix.shape[1]:
                part = mix[:, i : i + C].to(device)
                length = part.shape[-1]
                if length < C:
                    if length > C // 2 + 1:
                        part = nn.functional.pad(part, pad=(0, C - length), mode="reflect")
                    else:
                        part = nn.functional.pad(part, pad=(0, C - length, 0, 0), mode="constant", value=0)
                if is_half:
                    part = part.half()
                batch_data.append(part)
                batch_locations.append((i, length))
                i += step

                if len(batch_data) >= batch_size or i >= mix.shape[1]:
                    arr = torch.stack(batch_data, dim=0)
                    x = model(arr)
                    window = window_middle
                    if i - step == 0:
                        window = window_start
                    elif i >= mix.shape[1]:
                        window = window_finish
                    for j in range(len(batch_locations)):
                        start, l = batch_locations[j]
                        result[..., start : start + l] += x[j][..., :l].float().cpu() * window[..., :l]
                        counter[..., start : start + l] += window[..., :l]
                    batch_data = []
                    batch_locations = []

            estimated = (result / counter).cpu().numpy()
            np.nan_to_num(estimated, copy=False, nan=0.0)
            if length_init > 2 * border and border > 0:
                estimated = estimated[..., border:-border]

    if target_inst is None:
        return {k: v for k, v in zip(instruments, estimated)}
    return {target_inst: estimated[0]}


def _demix_roformer_arrays(
    prepared_wav: str,
    model_key: str,
    project_dir: str,
    gsv_dir: str,
    *,
    device: str,
    is_half: bool,
    overlap: int = 4,
    is_hyperace: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run one BS-RoFormer, Mel-Band RoFormer, or HyperACE v2 checkpoint and return
    ``(vocals, instrumental, sr)`` with shape ``(samples, channels)`` and float32 dtype.
    """
    import librosa
    import numpy as np
    import torch
    import yaml

    ckpt_path = _find_weight_file(project_dir, gsv_dir, f"{model_key}.ckpt")
    yaml_path = _find_weight_file(project_dir, gsv_dir, f"{model_key}.yaml")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"缺少分离模型权重：{ckpt_path}")

    model = None
    loader = None
    try:
        if is_hyperace:
            if not os.path.isfile(yaml_path):
                raise FileNotFoundError(f"缺少 HyperACE v2 配置文件：{yaml_path}")
            with open(yaml_path, "r", encoding="utf-8") as fh:
                config = yaml.load(fh, Loader=yaml.FullLoader)
            model_cfg = dict(config["model"])
            model_cfg["use_torch_checkpoint"] = False
            mod = _load_hyperace_module(project_dir, gsv_dir)
            model = mod.BSRoformer(**model_cfg)
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(state_dict)
            model = model.half().to(device) if is_half else model.to(device)
            model.eval()
            config.setdefault("inference", {})["batch_size"] = 1
            if overlap:
                config["inference"]["num_overlap"] = max(2, int(overlap))
        else:
            from bsroformer import Roformer_Loader

            loader = Roformer_Loader(
                model_path=ckpt_path,
                config_path=yaml_path,
                device=device,
                is_half=is_half,
            )
            config = loader.config
            model = loader.model
            model.eval()
            if isinstance(config, dict):
                config.setdefault("inference", {})["batch_size"] = 1
                if overlap:
                    config["inference"]["num_overlap"] = max(2, int(overlap))

        sr_target = int(config.get("audio", {}).get("sample_rate", 44100))
        mix, sr = librosa.load(prepared_wav, sr=sr_target, mono=False)
        if mix.ndim == 1:
            mix = np.stack([mix, mix], axis=0)
        mix_orig = mix.astype(np.float32, copy=True)

        mixture = torch.tensor(mix_orig, dtype=torch.float32)
        res = _demix_track_generic(model, config, mixture, device, is_half)

        target_inst = config.get("training", {}).get("target_instrument")
        if target_inst is not None:
            est = np.asarray(res[target_inst], dtype=np.float32)
            other = mix_orig - est
            if str(target_inst).strip().lower() in (
                "instrumental",
                "instrument",
                "other",
                "accompaniment",
            ):
                inst_arr, voc_arr = est, other
            else:
                voc_arr, inst_arr = est, other
        else:
            instruments = config.get("training", {}).get("instruments", [])
            voc_key = next((k for k in instruments if "vocal" in str(k).lower()), instruments[0])
            inst_key = next((k for k in instruments if k != voc_key), instruments[-1])
            voc_arr = np.asarray(res[voc_key], dtype=np.float32)
            inst_arr = np.asarray(res[inst_key], dtype=np.float32)

        return voc_arr.T.copy(), inst_arr.T.copy(), int(sr)
    finally:
        if model is not None:
            try:
                del model
            except Exception:
                pass
        if loader is not None:
            try:
                del loader
            except Exception:
                pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def separate_audio(
    input_path: str,
    output_dir: str,
    model_key: str,
    project_dir: str,
    *,
    agg: int = 10,
    overlap: int = 4,
) -> tuple[str, str]:
    """Separate ``input_path`` into ``(vocals_path, instrumental_path)``."""
    gsv_dir = os.path.join(os.path.abspath(project_dir), "GPT-SoVITS")
    uvr5_dir = os.path.join(gsv_dir, "tools", "uvr5")
    weights_dir = os.path.join(uvr5_dir, "uvr5_weights")
    if not os.path.isdir(uvr5_dir):
        raise RuntimeError(f"未找到内置 UVR5 目录：{uvr5_dir}")

    os.makedirs(output_dir, exist_ok=True)
    stem = Path(input_path).stem

    for p in (uvr5_dir, gsv_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import numpy as np
    import soundfile as sf
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_half = device == "cuda"
    ffmpeg_bin = _find_ffmpeg(gsv_dir)

    _emit("progress", pct=6, stage="正在预处理音频格式（44.1kHz 立体声）…")
    with tempfile.TemporaryDirectory(prefix="mambotts_uvr_") as tmp_dir:
        prepared = _ensure_stereo_44100(input_path, tmp_dir, ffmpeg_bin)

        old_cwd = os.getcwd()
        os.chdir(gsv_dir)
        try:
            # 1. 2026.12 Flagship 3-Model Ensemble: HyperACE v2 (inst + voc) + Mel-Band Deux
            if model_key == "ensemble_hyperacev2_deux":
                _emit("progress", pct=15, stage="融合 1/3：运行 Mel-Band Deux 双轨直出模型…")
                voc_deux, inst_deux, sr = _demix_roformer_arrays(
                    prepared,
                    "becruily_deux",
                    project_dir,
                    gsv_dir,
                    device=device,
                    is_half=is_half,
                    overlap=overlap,
                    is_hyperace=False,
                )

                _emit("progress", pct=42, stage="融合 2/3：运行 HyperACE v2 伴奏专精模型…")
                _voc_hi, inst_hyper, _sr2 = _demix_roformer_arrays(
                    prepared,
                    "bs_roformer_inst_hyperacev2",
                    project_dir,
                    gsv_dir,
                    device=device,
                    is_half=is_half,
                    overlap=overlap,
                    is_hyperace=True,
                )

                _emit("progress", pct=68, stage="融合 3/3：运行 HyperACE v2 人声专精模型…")
                voc_hyper, _inst_hv, _sr3 = _demix_roformer_arrays(
                    prepared,
                    "bs_roformer_voc_hyperacev2",
                    project_dir,
                    gsv_dir,
                    device=device,
                    is_half=is_half,
                    overlap=overlap,
                    is_hyperace=True,
                )

                _emit("progress", pct=92, stage="正在融合三模型结果并导出高清 WAV…")
                n = min(len(inst_deux), len(inst_hyper), len(voc_deux), len(voc_hyper))
                inst_out_arr = 0.55 * inst_hyper[:n] + 0.45 * inst_deux[:n]
                voc_out_arr = 0.55 * voc_hyper[:n] + 0.45 * voc_deux[:n]

                vocal_out = os.path.join(output_dir, f"{stem}_人声.wav")
                inst_out = os.path.join(output_dir, f"{stem}_伴奏.wav")
                sf.write(vocal_out, np.clip(voc_out_arr, -1.0, 1.0), sr, subtype="PCM_16")
                sf.write(inst_out, np.clip(inst_out_arr, -1.0, 1.0), sr, subtype="PCM_16")
                return vocal_out, inst_out

            # 2. Classic 2-Model Ensemble (BS-RoFormer ep317 + Mel-Band Becruily Instrumental)
            if model_key == "ensemble_bs_mel_becruily":
                _emit("progress", pct=18, stage="融合 1/2：运行 Mel-Band RoFormer 伴奏专精模型…")
                voc_mel, inst_mel, sr = _demix_roformer_arrays(
                    prepared,
                    "mel_band_roformer_instrumental_becruily",
                    project_dir,
                    gsv_dir,
                    device=device,
                    is_half=is_half,
                    overlap=overlap,
                )

                _emit("progress", pct=58, stage="融合 2/2：运行 BS-RoFormer 人声专精模型…")
                voc_bs, inst_bs, _sr2 = _demix_roformer_arrays(
                    prepared,
                    "model_bs_roformer_ep_317_sdr_12.9755",
                    project_dir,
                    gsv_dir,
                    device=device,
                    is_half=is_half,
                    overlap=overlap,
                )

                _emit("progress", pct=88, stage="正在融合双模型结果并导出…")
                n = min(len(inst_mel), len(inst_bs), len(voc_mel), len(voc_bs))
                inst_out_arr = 0.65 * inst_mel[:n] + 0.35 * inst_bs[:n]
                voc_out_arr = 0.65 * voc_bs[:n] + 0.35 * voc_mel[:n]

                vocal_out = os.path.join(output_dir, f"{stem}_人声.wav")
                inst_out = os.path.join(output_dir, f"{stem}_伴奏.wav")
                sf.write(vocal_out, np.clip(voc_out_arr, -1.0, 1.0), sr, subtype="PCM_16")
                sf.write(inst_out, np.clip(inst_out_arr, -1.0, 1.0), sr, subtype="PCM_16")
                return vocal_out, inst_out

            # 3. Single RoFormer / Deux / HyperACE v2 model
            if "hyperace" in model_key.lower() or "roformer" in model_key.lower() or "deux" in model_key.lower():
                is_hyper = "hyperace" in model_key.lower()
                _emit("progress", pct=28, stage=f"正在 GPU 运行 {model_key}（overlap={overlap}）…")
                voc_arr, inst_arr, sr = _demix_roformer_arrays(
                    prepared,
                    model_key,
                    project_dir,
                    gsv_dir,
                    device=device,
                    is_half=is_half,
                    overlap=overlap,
                    is_hyperace=is_hyper,
                )
                _emit("progress", pct=90, stage="正在导出人声与伴奏文件…")
                vocal_out = os.path.join(output_dir, f"{stem}_人声.wav")
                inst_out = os.path.join(output_dir, f"{stem}_伴奏.wav")
                sf.write(vocal_out, np.clip(voc_arr, -1.0, 1.0), sr, subtype="PCM_16")
                sf.write(inst_out, np.clip(inst_arr, -1.0, 1.0), sr, subtype="PCM_16")
                return vocal_out, inst_out

            # 4. Classic UVR5 VR / DeEcho models
            tmp_vocals = os.path.join(tmp_dir, "vocals")
            tmp_inst = os.path.join(tmp_dir, "inst")
            os.makedirs(tmp_vocals, exist_ok=True)
            os.makedirs(tmp_inst, exist_ok=True)
            pre_fun = None
            try:
                from vr import AudioPre, AudioPreDeEcho

                pth_path = os.path.join(weights_dir, f"{model_key}.pth")
                if not os.path.isfile(pth_path):
                    raise FileNotFoundError(f"缺少分离模型权重：{pth_path}")
                _emit("progress", pct=30, stage=f"正在加载分离模型 {model_key}（{device.upper()}）…")
                cls = AudioPreDeEcho if "DeEcho" in model_key else AudioPre
                pre_fun = cls(
                    agg=int(agg),
                    model_path=pth_path,
                    device=device,
                    is_half=is_half,
                )
                _emit("progress", pct=50, stage="正在 GPU 处理音频…")
                pre_fun._path_audio_(prepared, tmp_inst, tmp_vocals, "wav", "HP3" in model_key)
            finally:
                if pre_fun is not None:
                    try:
                        del pre_fun
                    except Exception:
                        pass
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            _emit("progress", pct=90, stage="正在整理导出文件…")
            raw_vocal = _pick_newest_audio(tmp_vocals)
            raw_inst = _pick_newest_audio(tmp_inst)
            if not raw_vocal and not raw_inst:
                raise RuntimeError("分离执行完成，但未生成输出音频文件。")

            vocal_out = ""
            inst_out = ""
            if raw_vocal:
                suffix = "去混响" if "DeEcho" in model_key else "人声"
                vocal_out = os.path.join(output_dir, f"{stem}_{suffix}.wav")
                shutil.copyfile(raw_vocal, vocal_out)
            if raw_inst:
                suffix = "混响残余" if "DeEcho" in model_key else "伴奏"
                inst_out = os.path.join(output_dir, f"{stem}_{suffix}.wav")
                shutil.copyfile(raw_inst, inst_out)
            return vocal_out, inst_out
        finally:
            os.chdir(old_cwd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MamboTTS UVR5/RoFormer separation worker")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="ensemble_hyperacev2_deux")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--agg", type=int, default=10)
    parser.add_argument("--overlap", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        vocals, inst = separate_audio(
            args.input,
            args.output_dir,
            args.model,
            args.project_dir,
            agg=args.agg,
            overlap=args.overlap,
        )
        _emit("done", ok=True, vocals=vocals, instrumental=inst, message="分离完成")
        return 0
    except Exception as exc:
        _emit("done", ok=False, vocals="", instrumental="", message=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
