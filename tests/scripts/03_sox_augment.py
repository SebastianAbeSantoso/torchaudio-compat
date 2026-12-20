# Data augmentation the way many 2021-2023 training scripts did it.
import random, sys
import torch
import torchaudio

waveform, sr = torchaudio.load(sys.argv[1] + "/pcm16_mono_16k.wav")
random.seed(0)
speed = random.choice(["0.9", "1.0", "1.1"])
effects = [["speed", speed], ["rate", str(sr)], ["gain", "-n"], ["lowpass", "-1", "300"],
           ["pad", "0", "0.1"], ["channels", "1"]]
augmented, new_sr = torchaudio.sox_effects.apply_effects_tensor(waveform, sr, effects)
print(augmented.shape, new_sr)
assert new_sr == sr and torch.isfinite(augmented).all()
