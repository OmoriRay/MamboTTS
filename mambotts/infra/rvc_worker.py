"""Standalone subprocess worker for local RVC v1/v2 voice conversion & song mixing.

Executed via ``GPT-SoVITS\\runtime\\python.exe -m mambotts.infra.rvc_worker`` so it
reuses the bundled CUDA PyTorch + transformers + faiss runtime with zero ``fairseq``
dependency and releases 100% of VRAM immediately when done.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np


def _ensure_inferrvc_submodules() -> None:
    """Register ``inferrvc`` package stub pointing at its site-packages path so importing
    ``inferrvc.rmvpe`` / ``inferrvc.infer_pack.models`` skips ``inferrvc/__init__.py``
    (which unnecessarily imports ``fairseq``)."""
    if "inferrvc" in sys.modules:
        return
    spec = importlib.util.find_spec("inferrvc")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("未安装 inferrvc 推理库（请在 GPT-SoVITS runtime 中安装 inferrvc）")
    pkg = types.ModuleType("inferrvc")
    pkg.__path__ = list(spec.submodule_search_locations)
    pkg.__package__ = "inferrvc"
    sys.modules["inferrvc"] = pkg


def _emit(event: str, **payload) -> None:
    print(json.dumps({"event": event, **payload}, ensure_ascii=False), flush=True)


def _find_ffmpeg(project_dir: str) -> str:
    gsv_dir = os.path.join(os.path.abspath(project_dir), "GPT-SoVITS")
    for root, _dirs, files in os.walk(gsv_dir):
        if "ffmpeg.exe" in files:
            return os.path.join(root, "ffmpeg.exe")
    return "ffmpeg"


def _load_audio_mono_16k(input_path: str, ffmpeg_bin: str) -> np.ndarray:
    import soundfile as sf

    with tempfile.TemporaryDirectory(prefix="mambotts_rvc_in_") as tmp_dir:
        wav_path = os.path.join(tmp_dir, "in_16k.wav")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                input_path,
                "-vn",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                "16000",
                wav_path,
            ],
            capture_output=True,
            creationflags=flags,
        )
        if proc.returncode != 0 or not os.path.isfile(wav_path):
            stderr = (proc.stderr or b"").decode("utf-8", errors="ignore")[-400:]
            raise RuntimeError(f"FFmpeg 音频解码失败：{stderr or '未知错误'}")
        audio, _sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return np.ascontiguousarray(audio, dtype=np.float32)


def _load_stereo_at_sr(path: str, target_sr: int, ffmpeg_bin: str) -> np.ndarray:
    import soundfile as sf

    with tempfile.TemporaryDirectory(prefix="mambotts_mix_") as tmp_dir:
        wav_path = os.path.join(tmp_dir, "track.wav")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                path,
                "-vn",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "2",
                "-ar",
                str(target_sr),
                wav_path,
            ],
            capture_output=True,
            creationflags=flags,
        )
        if proc.returncode != 0 or not os.path.isfile(wav_path):
            raise RuntimeError(f"混音解码失败：{path}")
        audio, _sr = sf.read(wav_path, dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        return audio


def mix_vocals_and_instrumental(
    vocals_path: str,
    inst_path: str,
    out_path: str,
    project_dir: str,
    *,
    vocals_db: float = 0.0,
    inst_db: float = 0.0,
    target_sr: int = 44100,
) -> str:
    """Mix converted vocals with instrumental track and peak-limit safely."""
    import soundfile as sf

    ffmpeg_bin = _find_ffmpeg(project_dir)
    v = _load_stereo_at_sr(vocals_path, target_sr, ffmpeg_bin)
    i = _load_stereo_at_sr(inst_path, target_sr, ffmpeg_bin)
    max_len = max(len(v), len(i))
    if len(v) < max_len:
        v = np.pad(v, ((0, max_len - len(v)), (0, 0)))
    if len(i) < max_len:
        i = np.pad(i, ((0, max_len - len(i)), (0, 0)))

    v_gain = float(10.0 ** (vocals_db / 20.0))
    i_gain = float(10.0 ** (inst_db / 20.0))
    mixed = v * v_gain + i * i_gain
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sf.write(out_path, mixed, target_sr, subtype="PCM_16")
    return out_path


def _load_rvc_synthesizer(pth_path: str, device, is_half: bool):
    import torch

    _ensure_inferrvc_submodules()
    from inferrvc.infer_pack.models import (
        SynthesizerTrnMs256NSFsid,
        SynthesizerTrnMs256NSFsid_nono,
        SynthesizerTrnMs768NSFsid,
        SynthesizerTrnMs768NSFsid_nono,
    )

    cpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    tgt_sr = cpt["config"][-1]
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
    if_f0 = int(cpt.get("f0", 1))
    version = cpt.get("version", "v1")

    if version == "v1":
        cls = SynthesizerTrnMs256NSFsid if if_f0 == 1 else SynthesizerTrnMs256NSFsid_nono
    else:
        cls = SynthesizerTrnMs768NSFsid if if_f0 == 1 else SynthesizerTrnMs768NSFsid_nono

    net_g = cls(*cpt["config"], is_half=is_half)
    if hasattr(net_g, "enc_q"):
        del net_g.enc_q
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval().to(device)
    net_g = net_g.half() if is_half else net_g.float()
    return net_g, tgt_sr, if_f0, version


def _load_contentvec(contentvec_dir: str, device, is_half: bool):
    from transformers import HubertModel

    if not os.path.isfile(os.path.join(contentvec_dir, "config.json")):
        raise FileNotFoundError(f"缺少 RVC 基础模型 ContentVec：{contentvec_dir}")
    model = HubertModel.from_pretrained(contentvec_dir)
    model.eval().to(device)
    model = model.half() if is_half else model.float()
    return model


def _infer_chunk(
    chunk_16k: np.ndarray,
    hubert,
    rmvpe_model,
    net_g,
    *,
    device,
    is_half: bool,
    if_f0: int,
    version: str,
    f0_up_key: float,
    index,
    big_npy,
    index_rate: float,
    protect: float,
) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    sr = 16000
    window = 160
    f0_min = 50.0
    f0_max = 1100.0
    f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)

    audio_t = torch.from_numpy(chunk_16k).unsqueeze(0).to(device)
    audio_t = audio_t.half() if is_half else audio_t.float()

    with torch.no_grad():
        out = hubert(audio_t, output_hidden_states=True)
        feats = out.hidden_states[9] if version == "v1" else out.last_hidden_state
        if protect < 0.5 and index is not None and big_npy is not None and index_rate > 0:
            feats0 = feats.clone()
        else:
            feats0 = None

        if index is not None and big_npy is not None and index_rate > 0:
            npy = feats[0].float().cpu().numpy()
            score, ix = index.search(npy, k=8)
            weight = np.square(1.0 / np.maximum(score, 1e-6))
            weight /= weight.sum(axis=1, keepdims=True)
            npy_retrieved = np.sum(big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)
            feats = (
                torch.from_numpy(npy_retrieved).unsqueeze(0).to(device).to(feats.dtype)
                * index_rate
                + (1.0 - index_rate) * feats
            )

        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        if feats0 is not None:
            feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)

        p_len = min(audio_t.shape[1] // window, feats.shape[1])
        feats = feats[:, :p_len, :]
        if feats0 is not None:
            feats0 = feats0[:, :p_len, :]

        sid = torch.tensor([0], device=device, dtype=torch.long)
        p_len_t = torch.tensor([p_len], device=device, dtype=torch.long)

        if if_f0 == 1:
            f0 = rmvpe_model.infer_from_audio(chunk_16k[None, :], thred=0.03)
            f0 = f0 * pow(2.0, f0_up_key / 12.0)
            if len(f0) < p_len:
                f0 = np.pad(f0, (0, p_len - len(f0)), mode="edge")
            else:
                f0 = f0[:p_len]

            f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
            f0_mel[f0_mel > 0] = (
                (f0_mel[f0_mel > 0] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
            )
            f0_mel[f0_mel <= 1.0] = 1.0
            f0_mel[f0_mel > 255.0] = 255.0
            pitch = torch.from_numpy(np.rint(f0_mel).astype(np.int64)).unsqueeze(0).to(device)
            pitchf = torch.from_numpy(f0.astype(np.float32)).unsqueeze(0).to(device)

            if feats0 is not None and protect < 0.5:
                pitchff = pitchf.clone()
                pitchff[pitchf > 0] = 1.0
                pitchff[pitchf < 1] = protect
                pitchff = pitchff.unsqueeze(-1).to(feats.dtype)
                feats = feats * pitchff + feats0 * (1.0 - pitchff)

            audio_out = net_g.infer(feats, p_len_t, pitch, pitchf, sid)[0][0, 0]
        else:
            audio_out = net_g.infer(feats, p_len_t, sid)[0][0, 0]

        return audio_out.float().cpu().numpy()


def convert_voice(
    input_path: str,
    model_pth: str,
    output_dir: str,
    project_dir: str,
    *,
    model_name: str = "RVC",
    index_path: str = "",
    pitch_shift: int = 0,
    index_rate: float = 0.75,
    protect: float = 0.33,
    instrumental_path: str = "",
    vocals_db: float = 0.0,
    inst_db: float = 0.0,
) -> tuple[str, str]:
    """Run local RVC voice conversion and optional instrumental mixing."""
    import soundfile as sf
    import torch

    _ensure_inferrvc_submodules()
    from inferrvc.rmvpe import RMVPE

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    is_half = device.type == "cuda"

    rvc_base = os.path.join(os.path.abspath(project_dir), "rvc_base")
    rmvpe_path = os.path.join(rvc_base, "rmvpe.pt")
    contentvec_dir = os.path.join(rvc_base, "contentvec")
    if not os.path.isfile(rmvpe_path):
        raise FileNotFoundError(f"缺少 RMVPE 音高模型：{rmvpe_path}")

    ffmpeg_bin = _find_ffmpeg(project_dir)
    _emit("progress", pct=10, stage="正在解码输入音频（16kHz 单声道）…")
    audio_16k = _load_audio_mono_16k(input_path, ffmpeg_bin)
    if audio_16k.size < 1600:
        raise RuntimeError("输入音频过短，无法进行声音替换。")

    _emit("progress", pct=25, stage=f"正在加载 RVC 模型与基础权重（{device.type.upper()}）…")
    hubert = _load_contentvec(contentvec_dir, device, is_half)
    net_g, tgt_sr, if_f0, version = _load_rvc_synthesizer(model_pth, device, is_half)
    rmvpe_model = RMVPE(rmvpe_path, is_half=is_half, device=device) if if_f0 == 1 else None

    index = None
    big_npy = None
    if index_path and os.path.isfile(index_path) and index_rate > 0:
        try:
            import faiss

            index = faiss.read_index(index_path)
            big_npy = index.reconstruct_n(0, index.ntotal)
        except Exception:
            index = None
            big_npy = None

    # Chunked sliding-window inference (15s core + 2s pad each side) to stay VRAM-safe
    sr = 16000
    chunk_sec = 15
    pad_sec = 2
    chunk_len = chunk_sec * sr
    pad_len = pad_sec * sr
    total_samples = len(audio_16k)
    n_chunks = max(1, int(np.ceil(total_samples / chunk_len)))
    out_parts: list[np.ndarray] = []

    try:
        for idx in range(n_chunks):
            start = idx * chunk_len
            end = min(total_samples, start + chunk_len)
            pad_start = max(0, start - pad_len)
            pad_end = min(total_samples, end + pad_len)
            left_pad = start - pad_start
            right_pad = pad_end - end

            segment = audio_16k[pad_start:pad_end]
            pct = 35 + int(45 * idx / n_chunks)
            _emit("progress", pct=pct, stage=f"正在 GPU 替换声音（{idx + 1}/{n_chunks} 段）…")
            converted = _infer_chunk(
                segment,
                hubert,
                rmvpe_model,
                net_g,
                device=device,
                is_half=is_half,
                if_f0=if_f0,
                version=version,
                f0_up_key=float(pitch_shift),
                index=index,
                big_npy=big_npy,
                index_rate=float(index_rate),
                protect=float(protect),
            )
            scale = tgt_sr / float(sr)
            trim_l = int(round(left_pad * scale))
            trim_r = int(round(right_pad * scale))
            if trim_r > 0 and trim_l < len(converted) - trim_r:
                converted = converted[trim_l : len(converted) - trim_r]
            elif trim_l < len(converted):
                converted = converted[trim_l:]
            out_parts.append(converted)
    finally:
        del hubert, net_g, rmvpe_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    full_audio = np.concatenate(out_parts) if out_parts else np.zeros(0, dtype=np.float32)
    peak = float(np.max(np.abs(full_audio))) if full_audio.size else 0.0
    if peak > 0.98:
        full_audio = full_audio * (0.98 / peak)

    os.makedirs(output_dir, exist_ok=True)
    stem = Path(input_path).stem
    safe_role = "".join(c for c in (model_name or "RVC") if c not in '<>:"/\\|?*').strip() or "RVC"
    vocals_out = os.path.join(output_dir, f"{stem}_{safe_role}_人声.wav")
    sf.write(vocals_out, full_audio, int(tgt_sr), subtype="PCM_16")

    mixed_out = ""
    if instrumental_path and os.path.isfile(instrumental_path):
        _emit("progress", pct=90, stage="正在与伴奏混音导出成品歌曲…")
        mixed_out = os.path.join(output_dir, f"{stem}_{safe_role}_成品.wav")
        mix_vocals_and_instrumental(
            vocals_out,
            instrumental_path,
            mixed_out,
            project_dir,
            vocals_db=vocals_db,
            inst_db=inst_db,
        )

    return vocals_out, mixed_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MamboTTS RVC voice conversion worker")
    parser.add_argument("--input", required=True)
    parser.add_argument("--model-pth", required=True)
    parser.add_argument("--index-path", default="")
    parser.add_argument("--model-name", default="RVC")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--pitch", type=int, default=0)
    parser.add_argument("--index-rate", type=float, default=0.75)
    parser.add_argument("--protect", type=float, default=0.33)
    parser.add_argument("--instrumental", default="")
    parser.add_argument("--vocals-db", type=float, default=0.0)
    parser.add_argument("--inst-db", type=float, default=0.0)
    args = parser.parse_args(argv)
    try:
        vocals_out, mixed_out = convert_voice(
            args.input,
            args.model_pth,
            args.output_dir,
            args.project_dir,
            model_name=args.model_name,
            index_path=args.index_path,
            pitch_shift=args.pitch,
            index_rate=args.index_rate,
            protect=args.protect,
            instrumental_path=args.instrumental,
            vocals_db=args.vocals_db,
            inst_db=args.inst_db,
        )
        _emit("done", ok=True, vocals=vocals_out, mixed=mixed_out, message="声音替换完成")
        return 0
    except Exception as exc:
        _emit("done", ok=False, vocals="", mixed="", message=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
