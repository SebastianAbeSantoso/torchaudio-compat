import sys, warnings
warnings.simplefilter("ignore")
from torchaudio.backend.common import AudioMetaData
from torchaudio.backend import soundfile_backend

meta = soundfile_backend.info(sys.argv[1] + "/pcm24_mono_48k.wav")
assert isinstance(meta, AudioMetaData)
print(meta.sample_rate, meta.bits_per_sample)
