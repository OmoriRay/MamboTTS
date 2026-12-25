"""Standalone subprocess worker for local UVR5 / RoFormer / Ensemble vocal separation.

Executed via ``GPT-SoVITS\\runtime\\python.exe mambotts/infra/uvr_worker.py`` so it
reuses the bundled CUDA PyTorch runtime and UVR5/RoFormer code without importing heavy
ML dependencies into the lightweight GUI process, and releases 100% of VRAM on exit.

Supports:
- Dual-model open-source Ensemble: BS-RoFormer (vocals) + Mel-Band RoFormer Becruily (instrumental)
- Mel-Band RoFormer Becruily Instrumental (dedicated high-fidelity instrumental model)
- BS-RoFormer ep_317 (fast high-quality vocals)
- HP5 / HP2 / VR-DeEchoDeReverb
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

SEPARATION_MODELS: list[tuple[str, str, str]] = [
    (
        "ensemble_bs_mel_becruily",
        "双模型融合（推荐 · BS-RoFormer + Mel-Band 伴奏专精 · 最高品质）",
        "ensemble",
    ),
    (
        "mel_band_roformer_instrumental_becruily",
        "Mel-Band RoFormer 伴奏专精（Becruily · 高频弦乐最通透）",
        "roformer",
    ),
    (
        "model_bs_roformer_ep_317_sdr_12.9755",
        "BS-RoFormer（人声专精 · 快速干净）",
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


def _demix_roformer_arrays(
    prepared_wav: str,
    model_key: str,
    project_dir: str,
    gsv_dir: str,
    *,
    device: str,
    is_half: bool,
    overlap: int = 4,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run one BS-RoFormer or Mel-Band RoFormer model and return ``(vocals, instrumental, sr)``
    with shape ``(samples, channels)`` and float32 dtype, correctly handling both
    vocal-target and instrumental-target checkpoints.
    """
    import librosa
    import numpy as np
    import torch
    from bsroformer import Roformer_Loader

    ckpt_path = _find_weight_file(project_dir, gsv_dir, f"{model_key}.ckpt")
    yaml_path = _find_weight_file(project_dir, gsv_dir, f"{model_key}.yaml")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"缺少分离模型权重：{ckpt_path}")

    loader = None
    try:
        loader = Roformer_Loader(
            model_path=ckpt_path,
            config_path=yaml_path,
            device=device,
            is_half=is_half,
        )
        if overlap and isinstance(loader.config, dict):
            loader.config.setdefault("inference", {})["num_overlap"] = max(2, int(overlap))

        sr_target = int(loader.config.get("audio", {}).get("sample_rate", 44100))
        mix, sr = librosa.load(prepared_wav, sr=sr_target, mono=False)
        if mix.ndim == 1:
            mix = np.stack([mix, mix], axis=0)
        mix_orig = mix.astype(np.float32, copy=True)

        loader.model.eval()
        mixture = torch.tensor(mix_orig, dtype=torch.float32)
        res = loader.demix_track(loader.model, mixture, device)

        target_inst = loader.config.get("training", {}).get("target_instrument")
        if target_inst is not None:
            est = np.asarray(res[target_inst], dtype=np.float32)
            other = mix_orig - est
            if str(target_inst).strip().lower() in ("instrumental", "other", "accompaniment"):
                inst_arr, voc_arr = est, other
            else:
                voc_arr, inst_arr = est, other
        else:
            instruments = loader.config.get("training", {}).get("instruments", [])
            voc_key = next((k for k in instruments if "vocal" in str(k).lower()), instruments[0])
            inst_key = next((k for k in instruments if k != voc_key), instruments[-1])
            voc_arr = np.asarray(res[voc_key], dtype=np.float32)
            inst_arr = np.asarray(res[inst_key], dtype=np.float32)

        return voc_arr.T.copy(), inst_arr.T.copy(), int(sr)
    finally:
        if loader is not None:
            try:
                del loader.model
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

    _emit("progress", pct=8, stage="正在预处理音频格式（44.1kHz 立体声）…")
    with tempfile.TemporaryDirectory(prefix="mambotts_uvr_") as tmp_dir:
        prepared = _ensure_stereo_44100(input_path, tmp_dir, ffmpeg_bin)

        old_cwd = os.getcwd()
        os.chdir(gsv_dir)
        try:
            # 1. Dual-model open-source Ensemble (BS-RoFormer + Mel-Band Becruily Instrumental)
            if model_key == "ensemble_bs_mel_becruily":
                _emit("progress", pct=18, stage="融合步骤 1/2：正在运行 Mel-Band RoFormer 伴奏专精模型…")
                voc_mel, inst_mel, sr = _demix_roformer_arrays(
                    prepared,
                    "mel_band_roformer_instrumental_becruily",
                    project_dir,
                    gsv_dir,
                    device=device,
                    is_half=is_half,
                    overlap=overlap,
                )

                _emit("progress", pct=58, stage="融合步骤 2/2：正在运行 BS-RoFormer 人声专精模型…")
                voc_bs, inst_bs, _sr2 = _demix_roformer_arrays(
                    prepared,
                    "model_bs_roformer_ep_317_sdr_12.9755",
                    project_dir,
                    gsv_dir,
                    device=device,
                    is_half=is_half,
                    overlap=overlap,
                )

                _emit("progress", pct=88, stage="正在进行双模型频段加权融合并导出…")
                n = min(len(inst_mel), len(inst_bs), len(voc_mel), len(voc_bs))
                # Favor Becruily Mel-Band for full, airy instrumentals; favor BS-RoFormer for crisp vocals
                inst_out_arr = 0.65 * inst_mel[:n] + 0.35 * inst_bs[:n]
                voc_out_arr = 0.65 * voc_bs[:n] + 0.35 * voc_mel[:n]

                vocal_out = os.path.join(output_dir, f"{stem}_人声.wav")
                inst_out = os.path.join(output_dir, f"{stem}_伴奏.wav")
                sf.write(vocal_out, np.clip(voc_out_arr, -1.0, 1.0), sr, subtype="PCM_16")
                sf.write(inst_out, np.clip(inst_out_arr, -1.0, 1.0), sr, subtype="PCM_16")
                return vocal_out, inst_out

            # 2. Single BS-RoFormer or Mel-Band RoFormer model (handles instrumental-target correctly)
            if "roformer" in model_key.lower():
                _emit("progress", pct=28, stage=f"正在 GPU 运行 {model_key}（overlap={overlap}）…")
                voc_arr, inst_arr, sr = _demix_roformer_arrays(
                    prepared,
                    model_key,
                    project_dir,
                    gsv_dir,
                    device=device,
                    is_half=is_half,
                    overlap=overlap,
                )
                _emit("progress", pct=90, stage="正在导出人声与伴奏文件…")
                vocal_out = os.path.join(output_dir, f"{stem}_人声.wav")
                inst_out = os.path.join(output_dir, f"{stem}_伴奏.wav")
                sf.write(vocal_out, np.clip(voc_arr, -1.0, 1.0), sr, subtype="PCM_16")
                sf.write(inst_out, np.clip(inst_arr, -1.0, 1.0), sr, subtype="PCM_16")
                return vocal_out, inst_out

            # 3. Classic UVR5 VR / DeEcho models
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
    parser.add_argument("--model", default="ensemble_bs_mel_becruily")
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
