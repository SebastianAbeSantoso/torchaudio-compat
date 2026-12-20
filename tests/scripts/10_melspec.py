import sys
import torchaudio
import torchaudio.transforms as T

waveform, sr = torchaudio.load(sys.argv[1] + "/ulaw_mono_8k.wav")
mel = T.MelSpectrogram(sample_rate=sr, n_fft=256, n_mels=40)(waveform)
print(mel.shape)
