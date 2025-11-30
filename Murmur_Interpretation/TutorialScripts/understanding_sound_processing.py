import librosa
import numpy as np
import soundfile as sf
from pathlib import Path

from IPython.core.pylabtools import figsize
from IPython.display import Audio
import matplotlib.pyplot as plt
from scipy.fft import fft
from scipy.signal import spectrogram



audio_file = Path("C:/Users/yashz/Desktop/YashPractice/MSc Project/YXZ1586/Murmur_Interpretation/dataset/normal/a0007.wav")


waveform, sampling_rate = librosa.load(audio_file,sr=None)
print(f"{sampling_rate} Hz")
print(waveform)


# Audio(waveform,rate=sampling_rate)

amplitude_range = np.max(waveform) -np.min(waveform)
audio_data , sampling_rate = sf.read(audio_file)
bit_depth = audio_data.dtype.itemsize

print(f"Amplitude Range: {amplitude_range}")
print(f"Bit Depth: {bit_depth} bits")


plt.figure(figsize=(8,4))
librosa.display.waveshow(waveform,sr = sampling_rate)
plt.xlabel('Time')
plt.ylabel('Amplitude')
plt.title('Audio Waveform')
plt.grid(True)
plt.show()


# Freq Spectrum
# Compute the FFT of the waveform
spectrum = fft(waveform)

# Frequency bins
frequencies = np.fft.fftfreq(len(spectrum), 1 / sampling_rate)

# Plot the frequency spectrum
plt.figure(figsize=(8, 4))
plt.plot(frequencies[:len(frequencies)//2], np.abs(spectrum[:len(spectrum)//2]))
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude')
plt.title('Frequency Spectrum')
plt.grid(True)
plt.show()


epsilon = 1e-40
f, t, Sxx = spectrogram(waveform, fs=sampling_rate)

# Plot the spectrogram with the constant added to Sxx
plt.figure(figsize=(8, 4))
plt.pcolormesh(t, f, 10 * np.log10(Sxx + epsilon))
plt.colorbar(label='Power/Frequency (dB/Hz)')
plt.xlabel('Time (s)')
plt.ylabel('Frequency (Hz)')
plt.title('Spectrogram')
plt.show()