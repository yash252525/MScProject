from pathlib import Path
import numpy as np
import soundfile as sf


ROOT = Path(r"/Murmur_Interpretation/preprocessed")


in_file  = ROOT / "Murmur" / "Artifact" / "a0001_44k.wav"
out_file = ROOT / "Murmur" / "Artifact" / "a0001_44k_loud.wav"


sig, sr = sf.read(in_file)

gain = 4.0                      # ≈ +12 dB
sig_boost = np.clip(sig * gain, -1.0, 1.0)

sf.write(out_file, sig_boost, sr)
print("Saved louder copy to:", out_file)