# Like the torchaudio 2.x "Audio I/O" tutorial.
import sys
import torchaudio

path = sys.argv[1] + "/pcm16_stereo_44k.wav"
metadata = torchaudio.info(path)
print(metadata)
waveform, sample_rate = torchaudio.load(path)
print(waveform.shape, sample_rate)
assert waveform.shape == (metadata.num_channels, metadata.num_frames)
