from pathlib import Path
import numpy as np, soundfile as sf
from audio_utils import (load_audio, peak_normalise, bandpass_filter,
                         wavelet_denoise, length_normalise, downsample_cascade, TARGET_SR)

raw = Path(r"C:\Users\yashz\Desktop\YashPractice\MSc Project\YXZ1586\Murmur_Interpretation\dataset\training-a\a0001.wav")

x = load_audio(raw);           print("load        :", x.min(), x.max(), x.std())
x = peak_normalise(x);         print("peak_norm   :", x.min(), x.max(), x.std())
x = bandpass_filter(x);        print("bandpass    :", x.min(), x.max(), x.std())
x = wavelet_denoise(x, alpha=0.05); print("wavelet     :", x.min(), x.max(), x.std())
x = length_normalise(x);       print("length_norm :", x.min(), x.max(), x.std(), len(x))

xd = downsample_cascade(x);    print("downsample  :", xd.min(), xd.max(), xd.std(), len(xd))

out = raw.parent.parent.parent / "preprocessed" / "_debug"
out.mkdir(parents=True, exist_ok=True)
sf.write(out/"a0001_fix_44k.wav", x, TARGET_SR, subtype="FLOAT")
sf.write(out/"a0001_fix_ds.wav",  xd, TARGET_SR//256, subtype="FLOAT")
print("Wrote:", out)
