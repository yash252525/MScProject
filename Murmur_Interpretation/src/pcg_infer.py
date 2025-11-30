from __future__ import annotations
import io, os, tempfile, math
from pathlib import Path
from typing import Union, Dict, Tuple, Optional, List

import numpy as np
import torch
import torch.nn as nn
import librosa
from scipy import signal

# For pre-processing sound inputs not using any elements from train.py
# train.py script only preferred for training
# pcg_infer is solely integrated with Streamlit

AudioInput = Union[str, Path, bytes, bytearray]


MIN_ACCEPT_SEC   = 30.0    
TRIM_HEAD_SEC    = 5.0     # drop first 5 s
TRIM_TAIL_SEC    = 5.0     # drop last 5 s
RECORDING_HINT_S = 40      # message
NUM_CROPS        = 3       # start, center, end averaging

def _bandpass(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    sos = signal.butter(5, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)

def _center_pad_crop(x: np.ndarray, target_len: int) -> np.ndarray:
    n = x.shape[0]
    if n == target_len: return x
    if n < target_len: return np.pad(x, (0, target_len - n))
    s = (n - target_len) // 2
    return x[s:s + target_len]

def _logmel(y: np.ndarray, sr: int, cfg: dict) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=int(cfg["n_fft"]),
        hop_length=int(cfg["hop_length"]),
        power=float(cfg["power"]),
        n_mels=int(cfg["n_mels"]),
        fmin=float(cfg["fmin"]),
        fmax=float(cfg["fmax"]),
    )

    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)

class CRNN(nn.Module):
    def __init__(self, n_classes: int, n_mels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.drop = nn.Dropout(0.3)
        freq_pooled = max(1, n_mels // 8)
        self.lstm = nn.LSTM(128*freq_pooled, 128, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(256, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.drop(self.conv(x))                      # [B,128,Fp,Tp]
        B, C, Fp, Tp = f.shape
        seq = f.permute(0, 3, 1, 2).contiguous().view(B, Tp, C * Fp)
        out, _ = self.lstm(seq)
        return self.classifier(out.mean(1))

def _load_audio_to_path(inp: AudioInput, filename_hint: Optional[str]) -> str:
    # For mp3/m4a, librosa needs a real path
    if isinstance(inp, (bytes, bytearray)):
        suffix = Path(filename_hint).suffix if filename_hint else ".bin"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(inp); tmp.flush(); tmp.close()
        return tmp.name
    else:
        return str(inp)

def load_checkpoint(ckpt_path: Union[str, Path]) -> Tuple[CRNN, dict, list]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    cfg, classes = ckpt["cfg"], ckpt["classes"]
    model = CRNN(n_classes=len(classes), n_mels=int(cfg["n_mels"]))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, cfg, classes

def _norm_entropy(p: np.ndarray) -> float:
    eps = 1e-12
    p = np.clip(p, eps, 1.0)
    H = -float((p * np.log(p)).sum())
    Hmax = math.log(len(p))
    return H / Hmax if Hmax > 0 else 0.0  # 0..1

@torch.inference_mode()
def infer_one_audio(
    audio: AudioInput,
    ckpt_path: Union[str, Path],
    thresh_path: Union[str, Path],
    filename_hint: Optional[str] = None,
) -> Dict:
    model, cfg, classes = load_checkpoint(ckpt_path)
    sr = int(cfg["sr"])
    target_len = int(cfg["target_len_sec"] * sr)

    # Decode
    tmp_path = _load_audio_to_path(audio, filename_hint)
    try:
        y, _ = librosa.load(tmp_path, sr=sr, mono=True)
    finally:
        if isinstance(audio, (bytes, bytearray)):
            try: os.remove(tmp_path)
            except OSError: pass

    if y.size == 0:
        raise ValueError(f"Empty audio. Please record at least {RECORDING_HINT_S}s.")

    duration_original = float(len(y) / sr)
    if duration_original < MIN_ACCEPT_SEC:
        raise ValueError(f"Recording too short, please record at least {RECORDING_HINT_S}s.")

    # Trim head/tail
    trim_head = int(TRIM_HEAD_SEC * sr)
    trim_tail = int(TRIM_TAIL_SEC * sr)
    if len(y) > (trim_head + trim_tail):
        y = y[trim_head: len(y) - trim_tail]
    duration_after_trim = float(len(y) / sr)

    # Quality before normalization
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms  = float(np.sqrt(np.mean(y**2))) if y.size else 0.0

    # Normalize
    if np.isfinite(peak) and peak >= 1e-6:
        y = (y / peak) * float(cfg["peak_norm"])

    # Phone mic band-pass override
    lo = max(30.0, float(cfg["band_low"]))
    hi = float(cfg["band_high"])
    y = _bandpass(y, sr, lo, hi)

    # Multi-crop averaging
    L = len(y);
    T = target_len
    stride_sec = float(cfg.get("stride_sec", 2.0))
    topk = int(cfg.get("topk_windows", 3))
    step = max(1, int(stride_sec * sr))
    starts = list(range(0, max(1, L - T + 1), step)) or [0]

    win_probs = []
    for s in starts:
        seg = y[s:s + T] if L >= T else np.pad(y, (0, T - L))
        logmel = _logmel(seg, sr, cfg)
        x = torch.from_numpy(logmel)[None, None, :, :]
        p = torch.softmax(model(x), dim=1)[0].cpu().numpy()
        win_probs.append(p)

    stack = np.stack(win_probs, 0)  # [num_windows, num_classes]
    final = np.zeros(stack.shape[1], dtype=np.float32)
    k = min(topk, stack.shape[0])
    for ci in range(stack.shape[1]):  # class-wise top-K mean
        idx = np.argsort(-stack[:, ci])[:k]
        final[ci] = float(stack[idx, ci].mean())
    probs = final

    # Thresholds
    with open(thresh_path, "r") as f:
        txt = f.read()
    t = float([s for s in txt.replace(" ", "").split("=") if s and s[0].isdigit()][0])

    murmur_idx = next((i for i, c in enumerate(classes) if c.lower().startswith("murmur")), 1)
    order = np.argsort(-probs)
    top1, top2 = int(order[0]), int(order[1])
    margin = float(probs[top1] - probs[top2])

    pred = top1
    if top1 == murmur_idx and probs[murmur_idx] < t:
        pred = top2 if top2 != murmur_idx else int(order[2]) if len(order) > 2 else top1

    Hn = _norm_entropy(probs)
    confidence = float(1.0 - Hn)
    uncertain = bool(confidence < 0.35 or margin < 0.05)

    return {
        "pred": classes[pred],
        "probs": {c: float(p) for c, p in zip(classes, probs)},
        "prob_murmur": float(probs[murmur_idx]),
        "murmur_flag": float(probs[murmur_idx]) >= t,
        "murmur_t": t,
        "classes": classes,
        "confidence": confidence,
        "margin_top2": margin,
        "uncertain": uncertain,
        "quality": {
            "duration_original_s": round(duration_original, 2),
            "duration_after_trim_s": round(duration_after_trim, 2),
            "peak_amp": round(peak, 3),
            "rms": round(rms, 3)
        },
        "policy": {
            "min_accept_sec": MIN_ACCEPT_SEC,
            "trim_head_sec": TRIM_HEAD_SEC,
            "trim_tail_sec": TRIM_TAIL_SEC,
            "user_recommend_record_sec": RECORDING_HINT_S
        },
        "preproc": {
            "bandpass_used_hz": [lo, hi],
            "num_crops": len(starts),
            "crop_starts_s": [round(s/sr, 2) for s in starts],
            "target_len_s": int(cfg["target_len_sec"]),
            "stride_sec": float(cfg.get("stride_sec", 2.0)),
            "topk_windows": int(cfg.get("topk_windows", 3))
        }
    }
