import sys, warnings
import torchaudio

warnings.simplefilter("ignore")
print(torchaudio.list_audio_backends())
if "soundfile" in torchaudio.list_audio_backends():
    torchaudio.set_audio_backend("soundfile")
print(torchaudio.get_audio_backend())
waveform, sr = torchaudio.load(sys.argv[1] + "/flac16_stereo_44k.flac")
print(waveform.shape, sr)
