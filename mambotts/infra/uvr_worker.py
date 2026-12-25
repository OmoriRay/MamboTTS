"""Standalone subprocess worker for local UVR5 / BS-RoFormer vocal separation.

Executed via ``GPT-SoVITS\\runtime\\python.exe -m mambotts.infra.uvr_worker`` so it
reuses the bundled CUDA PyTorch runtime and UVR5 weights without importing heavy
ML dependencies into the lightweight GUI process, and releases 100% of VRAM on exit.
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

SEPARATION_MODELS: list[tuple[str, str, str]] = [
    (
        "model_bs_roformer_ep_317_sdr_12.9755",
        "BS-RoFormer（推荐 · 最高品质人声/伴奏分离）",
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


def separate_audio(
    input_path: str,
    output_dir: str,
    model_key: str,
    project_dir: str,
    *,
    agg: int = 10,
) -> tuple[str, str]:
    """Separate ``input_path`` into ``(vocals_path, instrumental_path)``."""
    gsv_dir = os.path.join(os.path.abspath(project_dir), "GPT-SoVITS")
    uvr5_dir = os.path.join(gsv_dir, "tools", "uvr5")
    weights_dir = os.path.join(uvr5_dir, "uvr5_weights")
    if not os.path.isdir(uvr5_dir):
        raise RuntimeError(f"未找到内置 UVR5 目录：{uvr5_dir}")

    os.makedirs(output_dir, exist_ok=True)
    stem = Path(input_path).stem

    # Ensure GPT-SoVITS/tools/uvr5 imports resolve cleanly
    for p in (uvr5_dir, gsv_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_half = device == "cuda"
    ffmpeg_bin = _find_ffmpeg(gsv_dir)

    _emit("progress", pct=10, stage="正在预处理音频格式（44.1kHz 立体声）…")
    with tempfile.TemporaryDirectory(prefix="mambotts_uvr_") as tmp_dir:
        prepared = _ensure_stereo_44100(input_path, tmp_dir, ffmpeg_bin)
        tmp_vocals = os.path.join(tmp_dir, "vocals")
        tmp_inst = os.path.join(tmp_dir, "inst")
        os.makedirs(tmp_vocals, exist_ok=True)
        os.makedirs(tmp_inst, exist_ok=True)

        _emit("progress", pct=28, stage=f"正在加载分离模型 {model_key}（{device.upper()}）…")
        old_cwd = os.getcwd()
        os.chdir(gsv_dir)
        pre_fun = None
        try:
            if "roformer" in model_key.lower():
                from bsroformer import Roformer_Loader

                ckpt_path = os.path.join(weights_dir, f"{model_key}.ckpt")
                yaml_path = os.path.join(weights_dir, f"{model_key}.yaml")
                if not os.path.isfile(ckpt_path):
                    raise FileNotFoundError(f"缺少分离模型权重：{ckpt_path}")
                pre_fun = Roformer_Loader(
                    model_path=ckpt_path,
                    config_path=yaml_path,
                    device=device,
                    is_half=is_half,
                )
            else:
                from vr import AudioPre, AudioPreDeEcho

                pth_path = os.path.join(weights_dir, f"{model_key}.pth")
                if not os.path.isfile(pth_path):
                    raise FileNotFoundError(f"缺少分离模型权重：{pth_path}")
                cls = AudioPreDeEcho if "DeEcho" in model_key else AudioPre
                pre_fun = cls(
                    agg=int(agg),
                    model_path=pth_path,
                    device=device,
                    is_half=is_half,
                )

            _emit("progress", pct=50, stage="正在 GPU 分离人声与伴奏…")
            pre_fun._path_audio_(prepared, tmp_inst, tmp_vocals, "wav", "HP3" in model_key)
        finally:
            os.chdir(old_cwd)
            if pre_fun is not None:
                try:
                    del pre_fun
                except Exception:
                    pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        _emit("progress", pct=90, stage="正在整理导出人声与伴奏文件…")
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MamboTTS UVR5 separation worker")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="model_bs_roformer_ep_317_sdr_12.9755")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--agg", type=int, default=10)
    args = parser.parse_args(argv)
    try:
        vocals, inst = separate_audio(
            args.input,
            args.output_dir,
            args.model,
            args.project_dir,
            agg=args.agg,
        )
        _emit("done", ok=True, vocals=vocals, instrumental=inst, message="分离完成")
        return 0
    except Exception as exc:
        _emit("done", ok=False, vocals="", instrumental="", message=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
