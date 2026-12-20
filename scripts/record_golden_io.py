"""Record torchaudio.io and apply_codec results (run with torchaudio 2.8, or with the shim)."""
import io, json, os, sys, tempfile, warnings
warnings.simplefilter("ignore")
import torch, torchaudio
from torchaudio.io import StreamReader, StreamWriter, CodecConfig, AudioEffector
import torchaudio.functional as F

data, out = sys.argv[1], sys.argv[2]
P = lambda n: os.path.join(data, n)

def summary(t):
    t64 = t.to(torch.float64)
    return {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
            "sum": float(t64.sum()), "abssum": float(t64.abs().sum()),
            "head": [float(v) for v in t64.flatten()[:6]]}

def safe(fn):
    try:
        return fn()
    except Exception as e:  # noqa
        return {"error": type(e).__name__, "msg": str(e)[:200]}

def chunks_of(reader):
    res = []
    for chunks in reader.stream():
        res.append([None if c is None else {"shape": list(c.shape), "dtype": str(c.dtype).replace("torch.", ""), "pts": round(float(c.pts), 6)} for c in chunks])
    return res

def cat_all(reader, n):
    parts = [[] for _ in range(n)]
    for chunks in reader.stream():
        for i, c in enumerate(chunks):
            if c is not None:
                parts[i].append(c._elem if hasattr(c, "_elem") else c)
    return [summary(torch.cat(p)) if p else None for p in parts]

def si(r):
    out = []
    for i in range(r.num_src_streams):
        s = r.get_src_stream_info(i)
        d = dict(vars(s)); d.pop("metadata", None); d.pop("bit_rate", None)
        out.append(d)
    return out

res = {"version": torchaudio.__version__, "reader": {}, "writer": {}, "effector": {}, "codec": {}}
R = res["reader"]

def case(name, fn):
    R[name] = safe(fn)

def a1():
    r = StreamReader(P("pcm16_stereo_44k.wav")); r.add_audio_stream(4000)
    o = vars(r.get_out_stream_info(0))
    return {"src": si(r), "out": o, "chunks": chunks_of(r)}
case("a1_native_wav", a1)

def a1s():
    r = StreamReader(P("pcm16_stereo_44k.wav")); r.add_audio_stream(4000)
    return cat_all(r, 1)
case("a1_native_wav_data", a1s)

def a2():
    r = StreamReader(P("mp3_stereo_44k.mp3")); r.add_basic_audio_stream(4000, sample_rate=8000)
    return {"out": vars(r.get_out_stream_info(0)), "chunks": chunks_of(r)}
case("a2_mp3_8k", a2)

def a2s():
    r = StreamReader(P("mp3_stereo_44k.mp3")); r.add_basic_audio_stream(4000, sample_rate=8000)
    return cat_all(r, 1)
case("a2_mp3_8k_data", a2s)

def a3():
    r = StreamReader(P("flac16_stereo_44k.flac")); r.add_basic_audio_stream(-1, format="s16p", num_channels=1)
    return {"out": vars(r.get_out_stream_info(0)), "chunks": chunks_of(r), "data": None}
case("a3_flac_all_mono_s16", a3)

def a3s():
    r = StreamReader(P("flac16_stereo_44k.flac")); r.add_basic_audio_stream(-1, format="s16p", num_channels=1)
    return cat_all(r, 1)
case("a3_flac_all_mono_s16_data", a3s)

def a4():
    r = StreamReader(P("pcm16_mono_16k.wav"))
    r.add_basic_audio_stream(1024); r.add_basic_audio_stream(2048, sample_rate=8000)
    return {"num_out": r.num_out_streams, "chunks": chunks_of(r)}
case("a4_two_outputs", a4)

def a5():
    out = {}
    for mode in ("precise", "key", "any"):
        r = StreamReader(P("pcm16_mono_16k.wav")); r.add_basic_audio_stream(4000)
        r.seek(0.5, mode)
        out[mode] = {"chunks": chunks_of(r)}
    r = StreamReader(P("pcm16_mono_16k.wav")); r.add_basic_audio_stream(4000); r.seek(0.5)
    out["data"] = cat_all(r, 1)
    return out
case("a5_seek", a5)

def a6():
    r = StreamReader(P("pcm16_mono_16k.wav")); r.add_audio_stream(4000, filter_desc="aresample=8000,volume=0.5,aformat=sample_fmts=fltp")
    return {"out": vars(r.get_out_stream_info(0)), "data": cat_all(r, 1)}
case("a6_filter_desc", a6)

def a7():
    with open(P("vorbis_stereo_44k.ogg"), "rb") as f:
        r = StreamReader(f); r.add_basic_audio_stream(8192)
        return {"src": si(r), "data": cat_all(r, 1)}
case("a7_fileobj", a7)

def a7b():
    with open(P("pcm16_mono_16k.wav"), "rb") as f:
        b = f.read()
    r = StreamReader(io.BytesIO(b)); r.add_basic_audio_stream(8000)
    return cat_all(r, 1)
case("a7b_bytesio", a7b)

def a8():
    r = StreamReader(P("aac_stereo_44k.m4a")); r.add_basic_audio_stream(10000)
    return {"src": si(r), "chunks": chunks_of(r)}
case("a8_aac", a8)

def a9():
    r = StreamReader(P("pcm16_mono_16k.wav")); r.add_basic_audio_stream(1000)
    ready0 = r.is_buffer_ready()
    eof = r.fill_buffer()
    ready1 = r.is_buffer_ready()
    c = r.pop_chunks()
    r.remove_stream(0)
    return {"ready0": ready0, "eof": eof, "ready1": ready1, "chunk": list(c[0].shape), "pts": float(c[0].pts), "num_out": r.num_out_streams}
case("a9_buffer_api", a9)

def a10():
    r = StreamReader(P("pcm16_mono_16k.wav")); r.add_basic_audio_stream(1000, buffer_chunk_size=2)
    r.process_all_packets()
    return {"chunks": [list(c[0].shape) if c[0] is not None else None for c in [r.pop_chunks() for _ in range(5)]],}
case("a10_buffer_drop", a10)

V = P("video_64x48_10fps.mp4")
def v1():
    r = StreamReader(V); r.add_basic_video_stream(5)
    return {"src": si(r), "out": vars(r.get_out_stream_info(0)), "chunks": chunks_of(r)}
case("v1_rgb", v1)
case("v1_rgb_data", lambda: (lambda r: (r.add_basic_video_stream(5), cat_all(r, 1))[1])(StreamReader(V)))
case("v2_gray_small", lambda: (lambda r: (r.add_basic_video_stream(-1, frame_rate=5, width=32, height=24, format="gray"), {"out": vars(r.get_out_stream_info(0)), "data": cat_all(r, 1)})[1])(StreamReader(V)))
case("v3_native", lambda: (lambda r: (r.add_video_stream(3), {"out": vars(r.get_out_stream_info(0)), "data": cat_all(r, 1)})[1])(StreamReader(V)))
case("v3b_yuv444", lambda: (lambda r: (r.add_basic_video_stream(3, format="yuv444p"), cat_all(r, 1))[1])(StreamReader(V)))
case("v3c_bgr", lambda: (lambda r: (r.add_basic_video_stream(3, format="bgr24"), cat_all(r, 1))[1])(StreamReader(V)))
def v4():
    r = StreamReader(V); r.add_basic_video_stream(5); r.add_basic_audio_stream(8000)
    return {"chunks": chunks_of(r)}
case("v4_av", v4)
def v5():
    r = StreamReader(V); r.add_basic_video_stream(1); r.seek(0.75)
    return {"chunks": chunks_of(r)[:3]}
case("v5_seek", v5)

W = res["writer"]
wave = torch.sin(torch.linspace(0, 2000, 16000)).unsqueeze(1).repeat(1, 2) * 0.5  # [time, channel]
def probe(path_or_buf, fmt=None):
    r = StreamReader(path_or_buf, format=fmt)
    s = r.get_src_stream_info(r.default_audio_stream)
    r.add_audio_stream(-1)
    d = cat_all(r, 1)[0]
    return {"codec": s.codec, "format": s.format, "sr": s.sample_rate, "ch": s.num_channels, "back": d}
def w(name, ext, fn, fmt=None):
    def run():
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x." + ext)
            fn(p)
            return probe(p, fmt)
    W[name] = safe(run)
def w1(p):
    s = StreamWriter(p); s.add_audio_stream(16000, 2)
    with s.open(): s.write_audio_chunk(0, wave)
w("w1_wav_default", "wav", w1)
def w2(p):
    s = StreamWriter(p); s.add_audio_stream(16000, 2, encoder_format="s32")
    with s.open(): s.write_audio_chunk(0, wave[:8000]); s.write_audio_chunk(0, wave[8000:])
w("w2_wav_s32_two_chunks", "wav", w2)
def w3(p):
    s = StreamWriter(p); s.add_audio_stream(16000, 2, encoder_sample_rate=8000, encoder_num_channels=1)
    with s.open(): s.write_audio_chunk(0, wave)
w("w3_flac_8k_mono", "flac", w3)
def w4(p):
    s = StreamWriter(p, format="wav"); s.add_audio_stream(16000, 2, format="s16")
    with s.open(): s.write_audio_chunk(0, (wave * 32767).to(torch.int16))
w("w4_int16_input", "wav", w4)
def w5(p):
    s = StreamWriter(p); s.add_audio_stream(16000, 2, encoder="pcm_mulaw")
    with s.open(): s.write_audio_chunk(0, wave)
w("w5_mulaw", "wav", w5)
def w6(p):
    s = StreamWriter(p); s.add_audio_stream(16000, 2, codec_config=CodecConfig(bit_rate=64000))
    with s.open(): s.write_audio_chunk(0, wave)
w("w6_mp3", "mp3", w6)
def w7():
    buf = io.BytesIO()
    s = StreamWriter(buf, format="wav"); s.add_audio_stream(16000, 2)
    with s.open(): s.write_audio_chunk(0, wave)
    buf.seek(0)
    return probe(buf)
W["w7_bytesio"] = safe(w7)
def w8():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "v.mp4")
        frames = torch.zeros(10, 3, 48, 64, dtype=torch.uint8)
        for i in range(10):
            frames[i, 0] = i * 20
            frames[i, 1, :, : 32] = 200
        s = StreamWriter(p); s.add_video_stream(10, 64, 48); s.add_audio_stream(16000, 2)
        s.set_metadata({"title": "test"})
        with s.open():
            s.write_video_chunk(0, frames); s.write_audio_chunk(1, wave)
        r = StreamReader(p)
        info = si(r)
        r.add_basic_video_stream(-1)
        return {"src": info, "meta_title": r.get_metadata().get("title"), "back": cat_all(r, 1)}
W["w8_video"] = safe(w8)

E = res["effector"]
E["volume"] = safe(lambda: summary(AudioEffector(effect="volume=0.5").apply(wave, 16000)))
E["atempo"] = safe(lambda: summary(AudioEffector(effect="atempo=0.8").apply(wave, 16000)))
E["out_sr"] = safe(lambda: summary(AudioEffector(effect="lowpass=f=1000").apply(wave, 16000, output_sample_rate=8000)))
E["mulaw"] = safe(lambda: summary(AudioEffector(format="wav", encoder="pcm_mulaw").apply(wave, 16000)))
E["mp3"] = safe(lambda: summary(AudioEffector(format="mp3", codec_config=CodecConfig(bit_rate=32000)).apply(wave, 16000)))
E["ogg"] = safe(lambda: summary(AudioEffector(format="ogg", encoder="vorbis").apply(wave, 16000)))
E["stream"] = safe(lambda: [list(c.shape) for c in AudioEffector(effect="volume=2").stream(wave, 16000, frames_per_chunk=3000)])

C = res["codec"]
wcf = wave.t()
for name, kw in {"wav_ulaw": dict(format="wav", encoding="ULAW", bits_per_sample=8),
                 "wav_s16": dict(format="wav", encoding="PCM_S", bits_per_sample=16),
                 "mp3": dict(format="mp3"), "mp3_c": dict(format="mp3", compression=-9),
                 "vorbis": dict(format="vorbis"), "ogg": dict(format="ogg"), "flac": dict(format="flac"),
                 "gsm": dict(format="gsm")}.items():
    C[name] = safe(lambda kw=kw: summary(F.apply_codec(wcf, 16000, **kw)))
C["mp3_tc"] = safe(lambda: summary(F.apply_codec(wave, 16000, "mp3", channels_first=False)))

# How much each compression setting degrades a noisy signal (SNR in dB, after lining
# the output up with the input, since sox kept LAME's delay).
import numpy as np
gq = torch.Generator().manual_seed(0)
tq = torch.arange(32000) / 16000
noisy = (0.3 * torch.sin(2 * torch.pi * 440 * tq) + 0.2 * torch.sin(2 * torch.pi * 3100 * tq)
         + 0.05 * torch.randn(32000, generator=gq)).unsqueeze(0)


def snr(y):
    a, b = noisy[0].double().numpy(), y[0].double().numpy()
    best = None
    for d in range(0, 1700):
        m = min(len(a), len(b) - d)
        e = float(((b[d:d + m] - a[:m]) ** 2).sum())
        if best is None or e < best[0]:
            best = (e, m)
    return 10 * float(np.log10(float((a[:best[1]] ** 2).sum()) / max(best[0], 1e-12)))


Q = res["codec_quality"] = {}
for name, kw in {"mp3": {}, "mp3_32": dict(compression=32), "mp3_128": dict(compression=128),
                 "mp3_v0": dict(compression=-0.0), "mp3_v4": dict(compression=-4.2),
                 "mp3_v9": dict(compression=-9)}.items():
    Q[name] = safe(lambda kw=kw: snr(F.apply_codec(noisy, 16000, "mp3", **kw)))
for name, kw in {"ogg": {}, "ogg_0": dict(compression=0), "ogg_6": dict(compression=6),
                 "ogg_10": dict(compression=10)}.items():
    Q[name] = safe(lambda kw=kw: snr(F.apply_codec(noisy, 16000, "ogg", **kw)))
json.dump(res, open(out, "w"), indent=1)
print({k: sum("error" not in json.dumps(v)[:20] for v in res[k].values()) for k in ("reader", "writer", "effector", "codec", "codec_quality")})
