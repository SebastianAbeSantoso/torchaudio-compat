# Like the torchaudio "StreamWriter Basic Usage" tutorial.
import os, sys, tempfile
import torch
from torchaudio.io import StreamWriter, StreamReader

sample_rate = 8000
waveform = torch.sin(torch.linspace(0, 1000, sample_rate)).unsqueeze(1) * 0.3
path = os.path.join(tempfile.mkdtemp(), "out.flac")
s = StreamWriter(path)
s.add_audio_stream(sample_rate, num_channels=1)
with s.open():
    for i in range(0, sample_rate, 1000):
        s.write_audio_chunk(0, waveform[i:i + 1000])
r = StreamReader(path)
print(r.get_src_stream_info(0))
assert r.get_src_stream_info(0).codec == "flac"
