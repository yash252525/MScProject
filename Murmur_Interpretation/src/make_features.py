#!/usr/bin/env python3
"""
make_features.py

Creates high-SR (44.1k) log-mel features from ORIGINAL WAV files listed in a
metadata CSV. Output: .npy tensors + a features_meta.csv mapping.
"""
import argparse
from pathlib import Path
import csv

import numpy as np
import librosa
from scipy import signal
import yaml
from tqdm import tqdm


def peak_normalise(x: np.ndarray, target: float = 0.891) -> np.ndarray:
    p = float(np.max(np.abs(x))) if x.size else 0.0
    if not np.isfinite(p) or p < 1e-6:
        return x.astype(np.float32, copy=False)
    return (x / p * target).astype(np.float32, copy=False)


def bandpass(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    sos = signal.butter(5, [lo, hi], btype="bandpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, x.astype(np.float64, copy=False))
    return y.astype(np.float32, copy=False)


def center_pad_crop(x: np.ndarray, target_len: int) -> np.ndarray:
    n = len(x)
    if n == target_len:
        return x

    # shorter signal (append padding)
    if n < target_len:
        return np.pad(x, (0, target_len - n))

    # signal longer
    start = (n - target_len) // 2
    return x[start:start + target_len]


def compute_logmel(
    y: np.ndarray, sr: int, n_mels: int, n_fft: int, hop_length: int,
    fmin: float, fmax: float, power: float
) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, power=power,
        n_mels=n_mels, fmin=fmin, fmax=fmax,
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    return logmel.astype(np.float32, copy=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train.yaml")
    ap.add_argument("--meta")
    ap.add_argument("--out")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    sr = int(cfg["sr"])
    target_len = int(cfg["target_len_sec"] * sr)

    meta_csv = Path(args.meta or cfg["meta_csv"])
    audio_col = cfg.get("meta_audio_col", "path")
    out_dir = Path(args.out or cfg["features_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    df = pd.read_csv(meta_csv)
    if audio_col not in df.columns:
        raise SystemExit(f"Column `{audio_col}` not found in {meta_csv}")
    if "label" not in df.columns:
        raise SystemExit("Metadata must have a `label` column (Normal/Murmur/Artifact).")

    rows = []
    for _, r in tqdm(df.iterrows(), total=len(df), desc="Features"):
        wav_path = Path(r[audio_col])
        label = str(r["label"])
        if not wav_path.exists():
            continue

        y, _ = librosa.load(wav_path.as_posix(), sr=sr, mono=True)
        y = peak_normalise(y, target=float(cfg["peak_norm"]))
        y = bandpass(y, sr=sr, lo=float(cfg["band_low"]), hi=float(cfg["band_high"]))
        y = center_pad_crop(y, target_len)

        # 1D to 2D
        logmel = compute_logmel(
            y=y, sr=sr,
            n_mels=int(cfg["n_mels"]),
            n_fft=int(cfg["n_fft"]),
            hop_length=int(cfg["hop_length"]),
            fmin=float(cfg["fmin"]),
            fmax=float(cfg["fmax"]),
            power=float(cfg["power"]),
        )  # [n_mels, time frames]

        uid = wav_path.stem
        out_lab_dir = out_dir / label
        out_lab_dir.mkdir(parents=True, exist_ok=True)
        feat_path = out_lab_dir / f"{uid}.npy"  # fast for Numpy loading
        np.save(feat_path.as_posix(), logmel)

        rows.append({
            "feat_path": feat_path.as_posix(),
            "label": label,
            "orig_path": wav_path.as_posix(),
        })

    out_meta = out_dir / "features_meta.csv"
    with out_meta.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["feat_path", "label", "orig_path"])
        w.writeheader()
        w.writerows(rows)

    print(f"Saved {len(rows)} features.")
    print(f"Feature meta: {out_meta}")


if __name__ == "__main__":
    main()
