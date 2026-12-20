# Like the torchaudio "Audio Data Augmentation" tutorial: effects and codecs.
import sys
import torchaudio
import torchaudio.functional as F
from torchaudio.io import AudioEffector, CodecConfig

waveform, sr = torchaudio.load(sys.argv[1] + "/pcm16_mono_16k.wav")
effector = AudioEffector(effect="lowpass=frequency=300,atempo=0.8")
print(effector.apply(waveform.T, sr).shape)
for kwargs in ({"format": "wav", "encoder": "pcm_mulaw"}, {"format": "ogg", "encoder": "vorbis"},
               {"format": "mp3", "codec_config": CodecConfig(qscale=9)}):
    out = AudioEffector(**kwargs).apply(waveform.T, sr)
    print(kwargs["format"], out.shape)
    assert out.shape[0] >= waveform.shape[1]
for fmt in ("wav", "mp3", "vorbis"):
    print(fmt, F.apply_codec(waveform, sr, format=fmt).shape)
