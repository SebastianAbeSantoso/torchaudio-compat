import sys
import torchaudio

effects = [["remix", "-"], ["rate", "8000"], ["trim", "0", "1"]]
waveform, sr = torchaudio.sox_effects.apply_effects_file(sys.argv[1] + "/aac_stereo_44k.m4a", effects)
print(waveform.shape, sr)
assert waveform.shape == (1, 8000) and sr == 8000
