# Like the torchaudio "StreamReader Basic Usages" tutorial.
import sys
from torchaudio.io import StreamReader

streamer = StreamReader(src=sys.argv[1] + "/video_64x48_10fps.mp4")
for i in range(streamer.num_src_streams):
    print(streamer.get_src_stream_info(i))
streamer.add_basic_video_stream(frames_per_chunk=5, frame_rate=5, width=32, height=24)
streamer.add_basic_audio_stream(frames_per_chunk=8000, sample_rate=8000)
for i in range(streamer.num_out_streams):
    print(streamer.get_out_stream_info(i))
streamer.seek(0.5)
n = 0
for video, audio in streamer.stream():
    if video is not None:
        assert video.shape[1:] == (3, 24, 32)
        n += 1
print(n, "video chunks")
assert n >= 1
