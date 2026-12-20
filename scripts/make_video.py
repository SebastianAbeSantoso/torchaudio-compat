"""Write a small deterministic test video with an audio track (H.264 + AAC in MP4)."""
import os, sys
import numpy as np
import av

out = sys.argv[1]
w, h, fps, seconds, sr = 64, 48, 10, 1.5, 16000
path = os.path.join(out, "video_64x48_10fps.mp4")
with av.open(path, "w") as c:
    v = c.add_stream("libx264", rate=fps)
    v.width, v.height, v.pix_fmt = w, h, "yuv420p"
    v.options = {"preset": "veryfast", "crf": "18", "bf": "0"}
    a = c.add_stream("aac", rate=sr, layout="mono")
    for i in range(int(fps * seconds)):
        img = np.zeros((h, w, 3), np.uint8)
        img[..., 0] = (np.arange(w) * 4 + i * 10) % 256
        img[..., 1] = (np.arange(h)[:, None] * 5 + i * 7) % 256
        img[..., 2] = 128
        img[10:20, (i * 4) % 50:(i * 4) % 50 + 10] = 255
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        for p in v.encode(frame): c.mux(p)
    for p in v.encode(None): c.mux(p)
    t = np.arange(int(sr * seconds)) / sr
    x = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)[None]
    frame = av.AudioFrame.from_ndarray(x, format="fltp", layout="mono")
    frame.sample_rate = sr
    for p in a.encode(frame): c.mux(p)
    for p in a.encode(None): c.mux(p)
print(path, os.path.getsize(path))
