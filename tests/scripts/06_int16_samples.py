import sys
import torch
import torchaudio

waveform, sr = torchaudio.load(sys.argv[1] + "/pcm16_mono_16k.wav", normalize=False)
assert waveform.dtype == torch.int16, waveform.dtype
print(waveform.dtype, waveform.min().item(), waveform.max().item())
