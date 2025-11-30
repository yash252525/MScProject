
import numpy as np
import librosa
import pywt
from scipy import signal

# Sampling Rate
TARGET_SR = 44_100
TARGET_LEN_SEC = 9
TARGET_SAMPLES = TARGET_SR * TARGET_LEN_SEC

# 20–400 Hz band-pass (5th order Butterworth) at TARGET_SR
BANDPASS_SOS = signal.butter(
    N=5, Wn=[20, 400], btype="bandpass", fs=TARGET_SR, output="sos"
)

def load_audio(path: str, sr: int = TARGET_SR) -> np.ndarray:

    sig, _ = librosa.load(path, sr=sr, mono=True)
    return sig.astype(np.float32, copy=False)

def peak_normalise(sig: np.ndarray, target_peak: float = 0.891) -> np.ndarray:

    sig = sig.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(sig)))
    if not np.isfinite(peak) or peak < 1e-6:
        # Essentially silence; leave it as-is.
        return sig
    return (sig / peak) * target_peak

# def bandpass_filter(sig: np.ndarray) -> np.ndarray:
#     x = sig.astype(np.float64, copy=False)
#     if not np.isfinite(x).all():
#         x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
#     y = signal.sosfiltfilt(BANDPASS_SOS, x)
#     return y.astype(np.float32, copy=False)

def bandpass_filter(sig: np.ndarray, low_hz: int = 20, high_hz: int = 400,
                    sr: int = 44_100) -> np.ndarray:
    """Stable zero‑phase band‑pass using SOS; cutoffs configurable."""
    sos = signal.butter(N=5, Wn=[low_hz, high_hz], btype="bandpass",
                        fs=sr, output="sos")
    x = sig.astype(np.float64, copy=False)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    y = signal.sosfiltfilt(sos, x)
    return y.astype(np.float32, copy=False)



def wavelet_denoise(sig: np.ndarray,
                    wavelet: str = "coif5",
                    level: int = 3,
                    alpha: float = 0.05) -> np.ndarray:
    """
    Soft-threshold wavelet denoising.
    alpha controls aggressiveness (lower alpha = less denoising).
    """
    coeffs = pywt.wavedec(sig, wavelet=wavelet, level=level)
    for i in range(1, len(coeffs)):  # skip approximation at index 0
        thresh = alpha * np.max(np.abs(coeffs[i]))
        coeffs[i] = pywt.threshold(coeffs[i], thresh, mode="soft")
    out = pywt.waverec(coeffs, wavelet)
    # match input length (pywt can pad internally)
    return out[: len(sig)].astype(np.float32, copy=False)

def length_normalise(sig: np.ndarray,
                     target_len: int = TARGET_SAMPLES) -> np.ndarray:
    """Pad with zeros or centre-crop to fixed length."""
    n = len(sig)
    if n < target_len:
        return np.pad(sig, (0, target_len - n))
    if n > target_len:
        start = (n - target_len) // 2
        return sig[start:start + target_len]
    return sig

# def downsample_cascade(sig: np.ndarray) -> np.ndarray:
#     for factor in (8, 8, 4):
#         sig = signal.decimate(sig, factor, ftype="fir", zero_phase=True)
#     return sig.astype(np.float32, copy=False)



def downsample_cascade(sig: np.ndarray, factors=(8, 8, 4)) -> np.ndarray:
    """Cascade integer decimations; factors come from config."""
    x = sig
    for f in factors:
        x = signal.decimate(x, int(f), ftype="fir", zero_phase=True)
    return x.astype(np.float32, copy=False)