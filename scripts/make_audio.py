"""Write deterministic test audio files in many formats."""
import sys, os
import numpy as np
import soundfile as sf
import av

out = sys.argv[1]
rng = np.random.default_rng(0)

def signal(sr, seconds, channels):
    t = np.arange(int(sr * seconds)) / sr
    chans = [0.5 * np.sin(2 * np.pi * (220 * (c + 1)) * t) + 0.05 * rng.standard_normal(t.size) for c in range(channels)]
    return np.clip(np.stack(chans, axis=1), -1, 1).astype(np.float32)

specs = [
    ("pcm16_mono_16k.wav", 16000, 1, "WAV", "PCM_16"),
    ("pcm16_stereo_44k.wav", 44100, 2, "WAV", "PCM_16"),
    ("pcm24_mono_48k.wav", 48000, 1, "WAV", "PCM_24"),
    ("pcm32_stereo_16k.wav", 16000, 2, "WAV", "PCM_32"),
    ("pcmu8_mono_8k.wav", 8000, 1, "WAV", "PCM_U8"),
    ("float_mono_16k.wav", 16000, 1, "WAV", "FLOAT"),
    ("ulaw_mono_8k.wav", 8000, 1, "WAV", "ULAW"),
    ("flac16_stereo_44k.flac", 44100, 2, "FLAC", "PCM_16"),
    ("flac24_mono_48k.flac", 48000, 1, "FLAC", "PCM_24"),
    ("vorbis_stereo_44k.ogg", 44100, 2, "OGG", "VORBIS"),
    ("mp3_mono_16k.mp3", 16000, 1, "MP3", "MPEG_LAYER_III"),
    ("mp3_stereo_44k.mp3", 44100, 2, "MP3", "MPEG_LAYER_III"),
]
for name, sr, ch, fmt, sub in specs:
    sf.write(os.path.join(out, name), signal(sr, 1.5, ch), sr, format=fmt, subtype=sub)

# AAC in M4A through PyAV (bundled FFmpeg)
sr, ch = 44100, 2
x = signal(sr, 1.5, ch)
with av.open(os.path.join(out, "aac_stereo_44k.m4a"), "w") as c:
    s = c.add_stream("aac", rate=sr, layout="stereo")
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(x.T), format="fltp", layout="stereo")
    frame.sample_rate = sr
    for p in s.encode(frame): c.mux(p)
    for p in s.encode(None): c.mux(p)
print(sorted(os.listdir(out)))
