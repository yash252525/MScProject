import os, random, math
import numpy as np
import pandas as pd
import librosa
import torch
from torch.utils.data import Dataset
from scipy.signal import butter, sosfiltfilt

def _sos_bandpass(lo, hi, sr, order=4):
    return butter(order, [lo, hi], btype="band", fs=sr, output="sos")

def _bandpass(y, sr, lo, hi):
    sos = _sos_bandpass(lo, hi, sr)
    return sosfiltfilt(sos, y).astype(np.float32)

def _to_logmel(y, sr, n_mels, fmin, fmax, win_length, hop_length):
    n_fft = int(sr*win_length)
    hop = int(sr*hop_length)
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, fmin=fmin, fmax=fmax,
        n_fft=n_fft, hop_length=hop, power=2.0
    )
    logmel = librosa.power_to_db(S+1e-10).astype(np.float32)
    return logmel

def _add_noise_snr(y, snr_db):
    p_sig = np.mean(y**2) + 1e-12
    p_noise = p_sig / (10**(snr_db/10))
    noise = np.random.randn(*y.shape).astype(np.float32)
    noise = noise / (np.mean(noise**2)+1e-12)**0.5 * (p_noise**0.5)
    return (y + noise).astype(np.float32)

def _specaugment(mel, T=48, F=12):
    m = mel.copy()
    # time mask
    t = np.random.randint(0, T+1)
    t0 = np.random.randint(0, max(1, m.shape[1]-t))
    m[:, t0:t0+t] = m.mean()
    # freq mask
    f = np.random.randint(0, F+1)
    f0 = np.random.randint(0, max(1, m.shape[0]-f))
    m[f0:f0+f, :] = m.mean()
    return m

class PCGDatasetPWG(Dataset):
    def __init__(self, df, cfg, training=False):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.training = training
        self.classes = sorted(df["label"].unique().tolist())
        self.label2idx = {c:i for i,c in enumerate(self.classes)}
        self.sr = int(cfg["sr"])
        self.lo = float(cfg["band_low"]); self.hi = float(cfg["band_high"])
        self.n_mels = int(cfg["n_mels"])
        self.fmin = float(cfg["fmin"]); self.fmax = float(cfg["fmax"])
        self.win = float(cfg["win_length"]); self.hop = float(cfg["hop_length"])
        self.tstretch = cfg.get("time_stretch",[1.0,1.0])
        self.pshift = cfg.get("pitch_shift_semitones",[0.0,0.0])
        self.snr_rng = cfg.get("noise_snr_db",[0,0])
        self.mixup_alpha = float(cfg.get("mixup_alpha",0.0))

    def __len__(self): return len(self.df)

    def _load(self, path):
        y, sr = librosa.load(path, sr=self.sr, mono=True)
        return y.astype(np.float32)

    def _augment_wave(self, y):
        if np.random.rand()<0.5 and self.tstretch[0]<self.tstretch[1]:
            rate = np.random.uniform(self.tstretch[0], self.tstretch[1])
            y = librosa.effects.time_stretch(y, rate)
        if np.random.rand()<0.5 and self.pshift[0]<self.pshift[1]:
            semi = np.random.uniform(self.pshift[0], self.pshift[1])
            y = librosa.effects.pitch_shift(y, self.sr, semi)
        if np.random.rand()<0.5 and self.snr_rng[0]<self.snr_rng[1]:
            snr = np.random.uniform(self.snr_rng[0], self.snr_rng[1])
            y = _add_noise_snr(y, snr)
        return y

    def __getitem__(self, i):
        row = self.df.iloc[i]
        path = row["filepath"]
        y = self._load(path)
        y = _bandpass(y, self.sr, self.lo, self.hi)
        if self.training: y = self._augment_wave(y)

        mel = _to_logmel(y, self.sr, self.n_mels, self.fmin, self.fmax,
                         self.win, self.hop)
        if self.training:
            if np.random.rand()<0.7:
                mel = _specaugment(mel, self.cfg["specaug_time_mask"], self.cfg["specaug_freq_mask"])
        x = torch.from_numpy(mel)[None, ...]     # [1, n_mels, T]
        y_idx = self.label2idx[row["label"]]
        return x, y_idx
