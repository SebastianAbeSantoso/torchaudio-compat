import os, sys, tempfile
import torchaudio
import torchaudio.functional as F

waveform, sr = torchaudio.load(sys.argv[1] + "/mp3_stereo_44k.mp3")
resampled = F.resample(waveform, sr, 16000)
out = os.path.join(tempfile.mkdtemp(), "out.wav")
torchaudio.save(out, resampled, 16000, encoding="PCM_S", bits_per_sample=16)
print(torchaudio.info(out))
