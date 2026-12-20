# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Compare torchaudio.io and functional.apply_codec with torchaudio 2.8.0.

The recording (tests/golden/ta28_io.json) comes from scripts/record_golden_io.py
run on torchaudio 2.8.0 with FFmpeg 6.1 and libsox. This package uses the
FFmpeg in PyAV's wheels, which is newer, so a few results differ for reasons
outside this package; each such case says why.
"""
import io
import os
import sys
import tempfile

import pytest
import torch
import torchaudio

import torchaudio_compat
from conftest import DATA, assert_close, summary

torchaudio_compat.install()

from torchaudio.io import AudioEffector, CodecConfig, StreamReader, StreamWriter  # noqa: E402


@pytest.fixture(scope="module")
def gold():
  import json
  return json.loads((DATA.parent / "golden" / "ta28_io.json").read_text())


def P(name):
  return str(DATA / name)


V = P("video_64x48_10fps.mp4")

# YUV to RGB conversion and scaling use FFmpeg's swscale, whose SIMD code rounds
# differently on arm64 (macOS runners) and Windows builds: pixels move by a step
# or two there, so video sums are only checked loosely off Linux.
LINUX = sys.platform.startswith("linux")
VIDEO = {"rel": 1e-5, "head": 2e-5} if LINUX else {"rel": 1e-2, "head": 0.5}


def chunks_of(r):
  return [[None if c is None else {"shape": list(c.shape), "dtype": str(c.dtype)[6:],
                                   "pts": round(float(c.pts), 6)} for c in cs]
          for cs in r.stream()]


def cat_all(r, n):
  parts = [[] for _ in range(n)]
  for cs in r.stream():
    for i, c in enumerate(cs):
      if c is not None:
        parts[i].append(c._elem)
  return [summary(torch.cat(p)) if p else None for p in parts]


def src_info(r):
  out = []
  for i in range(r.num_src_streams):
    d = dict(vars(r.get_src_stream_info(i)))
    d.pop("metadata")
    d.pop("bit_rate")
    out.append(d)
  return out


def match(got, want, rel=1e-5, head=2e-5):
  """Compare recursively: tensor summaries with assert_close, the rest exactly."""
  if isinstance(want, dict) and "abssum" in want:
    assert_close(got, want, rel=rel, head=head)
  elif isinstance(want, dict):
    assert set(got) == set(want), (sorted(got), sorted(want))
    for k in want:
      match(got[k], want[k], rel, head)
  elif isinstance(want, list):
    assert len(got) == len(want), (got, want)
    for a, b in zip(got, want, strict=True):
      match(a, b, rel, head)
  elif isinstance(want, float):
    assert got == pytest.approx(want, abs=1e-6)
  else:
    assert got == want


def reader(path, setup):
  r = StreamReader(path)
  setup(r)
  return r


def test_native_wav(gold):
  r = reader(P("pcm16_stereo_44k.wav"), lambda r: r.add_audio_stream(4000))
  match({"src": src_info(r), "out": vars(r.get_out_stream_info(0)), "chunks": chunks_of(r)},
        gold["reader"]["a1_native_wav"])
  r = reader(P("pcm16_stereo_44k.wav"), lambda r: r.add_audio_stream(4000))
  match(cat_all(r, 1), gold["reader"]["a1_native_wav_data"])


def test_basic_audio_resample(gold):
  setup = lambda r: r.add_basic_audio_stream(4000, sample_rate=8000)  # noqa: E731
  r = reader(P("mp3_stereo_44k.mp3"), setup)
  match({"out": vars(r.get_out_stream_info(0)), "chunks": chunks_of(r)},
        gold["reader"]["a2_mp3_8k"])
  match(cat_all(reader(P("mp3_stereo_44k.mp3"), setup), 1), gold["reader"]["a2_mp3_8k_data"],
        rel=1e-4, head=1e-4)


def test_basic_audio_format_and_channels(gold):
  setup = lambda r: r.add_basic_audio_stream(-1, format="s16p", num_channels=1)  # noqa: E731
  r = reader(P("flac16_stereo_44k.flac"), setup)
  match({"out": vars(r.get_out_stream_info(0)), "chunks": chunks_of(r), "data": None},
        gold["reader"]["a3_flac_all_mono_s16"])
  match(cat_all(reader(P("flac16_stereo_44k.flac"), setup), 1),
        gold["reader"]["a3_flac_all_mono_s16_data"])


def test_two_outputs(gold):
  r = reader(P("pcm16_mono_16k.wav"),
             lambda r: (r.add_basic_audio_stream(1024), r.add_basic_audio_stream(2048, sample_rate=8000)))
  got = chunks_of(r)
  want = gold["reader"]["a4_two_outputs"]["chunks"]
  # The first output overflows its buffer while the second fills. torchaudio 2.8
  # kept reporting pts from 0 after dropping frames; here pts is the true time.
  assert [[c and c["shape"] for c in cs] for cs in got] == \
      [[c and c["shape"] for c in cs] for cs in want]
  assert [cs[1] and cs[1]["pts"] for cs in got] == [cs[1] and cs[1]["pts"] for cs in want]


@pytest.mark.parametrize("mode", ["precise", "key", "any"])
def test_seek(gold, mode):
  r = reader(P("pcm16_mono_16k.wav"), lambda r: r.add_basic_audio_stream(4000))
  r.seek(0.5, mode)
  match({"chunks": chunks_of(r)}, gold["reader"]["a5_seek"][mode])


def test_seek_data(gold):
  r = reader(P("pcm16_mono_16k.wav"), lambda r: r.add_basic_audio_stream(4000))
  r.seek(0.5)
  match(cat_all(r, 1), gold["reader"]["a5_seek"]["data"])
  with pytest.raises(ValueError, match="mode"):
    r.seek(0, "nope")


def test_filter_desc(gold):
  desc = "aresample=8000,volume=0.5,aformat=sample_fmts=fltp"
  r = reader(P("pcm16_mono_16k.wav"), lambda r: r.add_audio_stream(4000, filter_desc=desc))
  match({"out": vars(r.get_out_stream_info(0)), "data": cat_all(r, 1)},
        gold["reader"]["a6_filter_desc"], rel=1e-4, head=1e-4)


def test_file_objects(gold):
  with open(P("vorbis_stereo_44k.ogg"), "rb") as f:
    r = StreamReader(f)
    r.add_basic_audio_stream(8192)
    match({"src": src_info(r), "data": cat_all(r, 1)}, gold["reader"]["a7_fileobj"])
  with open(P("pcm16_mono_16k.wav"), "rb") as f:
    data = f.read()
  for src in (io.BytesIO(data), data):
    r = StreamReader(src)
    r.add_basic_audio_stream(8000)
    match(cat_all(r, 1), gold["reader"]["a7b_bytesio"])


def test_aac(gold):
  r = reader(P("aac_stereo_44k.m4a"), lambda r: r.add_basic_audio_stream(10000))
  got = {"src": src_info(r), "chunks": chunks_of(r)}
  want = gold["reader"]["a8_aac"]
  # FFmpeg 7 and later drop the AAC encoder's end padding, so the last chunk is
  # shorter with newer PyAV wheels.
  match(got["src"], want["src"])
  match(got["chunks"][:-1], want["chunks"][:-1])
  assert got["chunks"][-1][0]["shape"] in ([7174, 2], [7584, 2])


def test_buffer_api(gold):
  r = reader(P("pcm16_mono_16k.wav"), lambda r: r.add_basic_audio_stream(1000))
  ready0 = r.is_buffer_ready()
  eof = r.fill_buffer()
  ready1 = r.is_buffer_ready()
  (c,) = r.pop_chunks()
  r.remove_stream(0)
  match({"ready0": ready0, "eof": eof, "ready1": ready1, "chunk": list(c.shape),
         "pts": float(c.pts), "num_out": r.num_out_streams}, gold["reader"]["a9_buffer_api"])


def test_buffer_drops_old_chunks(gold):
  r = reader(P("pcm16_mono_16k.wav"), lambda r: r.add_basic_audio_stream(1000, buffer_chunk_size=2))
  with pytest.warns(UserWarning, match="Dropping the old frames"):
    r.process_all_packets()
  got = [list(c[0].shape) if c[0] is not None else None for c in [r.pop_chunks() for _ in range(5)]]
  match({"chunks": got}, gold["reader"]["a10_buffer_drop"])


def test_video_rgb(gold):
  r = reader(V, lambda r: r.add_basic_video_stream(5))
  match({"src": src_info(r), "out": vars(r.get_out_stream_info(0)), "chunks": chunks_of(r)},
        gold["reader"]["v1_rgb"])
  match(cat_all(reader(V, lambda r: r.add_basic_video_stream(5)), 1), gold["reader"]["v1_rgb_data"],
        **VIDEO)


@pytest.mark.parametrize("key,setup,rel", [
    # Scaling and YUV conversion go through FFmpeg's swscale, which changed slightly
    # between FFmpeg 6.1 and PyAV's; values move by a step or two in a few pixels.
    ("v2_gray_small", lambda r: r.add_basic_video_stream(-1, frame_rate=5, width=32, height=24,
                                                         format="gray"), 1e-4),
    ("v3_native", lambda r: r.add_video_stream(3), 1e-5),
    ("v3b_yuv444", lambda r: r.add_basic_video_stream(3, format="yuv444p"), 2e-4),
    ("v3c_bgr", lambda r: r.add_basic_video_stream(3, format="bgr24"), 1e-5),
])
def test_video_formats(gold, key, setup, rel):
  r = reader(V, setup)
  want = gold["reader"][key]
  tol = {"rel": max(rel, VIDEO["rel"]), "head": VIDEO["head"]}
  if key == "v3_native":
    tol = {"rel": rel}  # converted here, not by swscale
  if isinstance(want, dict):
    match({"out": vars(r.get_out_stream_info(0)), "data": cat_all(r, 1)}, want, **tol)
  else:
    match(cat_all(r, 1), want, **tol)


def test_audio_and_video_together(gold):
  r = reader(V, lambda r: (r.add_basic_video_stream(5), r.add_basic_audio_stream(8000)))
  got = chunks_of(r)
  want = gold["reader"]["v4_av"]["chunks"]
  # The last audio chunk is shorter for the same AAC padding reason as test_aac.
  match(got[:-1], want[:-1])
  assert got[-1][0] is None and got[-1][1]["pts"] == want[-1][1]["pts"]


def test_video_seek(gold):
  r = reader(V, lambda r: r.add_basic_video_stream(1))
  r.seek(0.75)
  match({"chunks": chunks_of(r)[:3]}, gold["reader"]["v5_seek"])


def test_reader_errors():
  r = StreamReader(P("pcm16_mono_16k.wav"))
  with pytest.raises(RuntimeError, match="video"):
    r.add_basic_video_stream(1)
  with pytest.raises(RuntimeError, match="No output stream"):
    next(r.stream())
  with pytest.raises(NotImplementedError, match="linear"):
    r.add_audio_stream(10, filter_desc="asplit[a][b];[a][b]amix")


WAVE = torch.sin(torch.linspace(0, 2000, 16000)).unsqueeze(1).repeat(1, 2) * 0.5


def probe(src, fmt=None):
  r = StreamReader(src, format=fmt)
  s = r.get_src_stream_info(r.default_audio_stream)
  r.add_audio_stream(-1)
  return {"codec": s.codec, "format": s.format, "sr": s.sample_rate, "ch": s.num_channels,
          "back": cat_all(r, 1)[0]}


def write(ext, fn):
  with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "x." + ext)
    fn(path)
    return probe(path)


def _w_default(p):
  s = StreamWriter(p)
  s.add_audio_stream(16000, 2)
  with s.open():
    s.write_audio_chunk(0, WAVE)


def _w_flac(p):
  s = StreamWriter(p)
  s.add_audio_stream(16000, 2, encoder_sample_rate=8000, encoder_num_channels=1)
  with s.open():
    s.write_audio_chunk(0, WAVE)


def _w_int16(p):
  s = StreamWriter(p, format="wav")
  s.add_audio_stream(16000, 2, format="s16")
  with s.open():
    s.write_audio_chunk(0, (WAVE * 32767).to(torch.int16))


def _w_mulaw(p):
  s = StreamWriter(p)
  s.add_audio_stream(16000, 2, encoder="pcm_mulaw")
  with s.open():
    s.write_audio_chunk(0, WAVE)


@pytest.mark.parametrize("key,ext,fn", [
    ("w1_wav_default", "wav", _w_default), ("w3_flac_8k_mono", "flac", _w_flac),
    ("w4_int16_input", "wav", _w_int16), ("w5_mulaw", "wav", _w_mulaw),
])
def test_writer(gold, key, ext, fn):
  match(write(ext, fn), gold["writer"][key])


def test_writer_rejects_unsupported_encoder_format():
  def fn(p):
    s = StreamWriter(p)
    s.add_audio_stream(16000, 2, encoder_format="s32")
    s.open()
  with pytest.raises(RuntimeError, match="does not support s32"):
    write("wav", fn)


def test_writer_two_chunks_and_bytesio(gold):
  buf = io.BytesIO()
  s = StreamWriter(buf, format="wav")
  s.add_audio_stream(16000, 2)
  with s.open():
    s.write_audio_chunk(0, WAVE[:8000])
    s.write_audio_chunk(0, WAVE[8000:])
  buf.seek(0)
  match(probe(buf), gold["writer"]["w7_bytesio"])


def test_writer_mp3(gold):
  def fn(p):
    s = StreamWriter(p)
    s.add_audio_stream(16000, 2, codec_config=CodecConfig(bit_rate=64000))
    with s.open():
      s.write_audio_chunk(0, WAVE)
  got, want = write("mp3", fn), gold["writer"]["w6_mp3"]
  # With newer PyAV, the MP3 header lacks LAME's encoder delay, so decoders keep
  # 529 samples of it at the start.
  assert got["sr"] == want["sr"] and got["ch"] == want["ch"] and got["format"] == want["format"]
  assert got["back"]["shape"] in ([16000, 2], [16529, 2])
  assert got["back"]["abssum"] == pytest.approx(want["back"]["abssum"], rel=1e-3)


def test_writer_video(gold):
  with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "v.mp4")
    frames = torch.zeros(10, 3, 48, 64, dtype=torch.uint8)
    for i in range(10):
      frames[i, 0] = i * 20
      frames[i, 1, :, :32] = 200
    s = StreamWriter(p)
    s.add_video_stream(10, 64, 48)
    s.add_audio_stream(16000, 2)
    s.set_metadata({"title": "test"})
    with s.open():
      s.write_video_chunk(0, frames)
      s.write_audio_chunk(1, WAVE)
    r = StreamReader(p)
    info = src_info(r)
    title = r.get_metadata().get("title")
    r.add_basic_video_stream(-1)
    got = {"src": info, "meta_title": title, "back": cat_all(r, 1)}
    del r  # Windows cannot delete a file that is still open
  want = gold["writer"]["w8_video"]
  # Newer x264 and AAC encoders give slightly different bit rates and pixels.
  for s in got["src"] + want["src"]:
    s.pop("num_frames", None)
  match(got, want, rel=1e-3 if LINUX else 2e-2, head=1)


@pytest.mark.parametrize("key,kwargs,apply_kwargs,rel", [
    ("volume", {"effect": "volume=0.5"}, {}, 1e-5),
    ("atempo", {"effect": "atempo=0.8"}, {}, 5e-5),
    ("out_sr", {"effect": "lowpass=f=1000"}, {"output_sample_rate": 8000}, 1e-5),
    ("mulaw", {"format": "wav", "encoder": "pcm_mulaw"}, {}, 1e-5),
    # Encoded with libsndfile's Vorbis here and FFmpeg's libvorbis in 2.8: same
    # codec, different defaults, so only the overall level is close.
    ("ogg", {"format": "ogg", "encoder": "vorbis"}, {}, 3e-2),
])
def test_effector(gold, key, kwargs, apply_kwargs, rel):
  got = summary(AudioEffector(**kwargs).apply(WAVE, 16000, **apply_kwargs))
  if rel >= 1e-2:
    want = gold["effector"][key]
    assert got["shape"] == want["shape"]
    assert got["abssum"] == pytest.approx(want["abssum"], rel=rel)
    return
  match(got, gold["effector"][key], rel=rel, head=1e-4)


def test_effector_mp3_and_stream(gold):
  got = AudioEffector(format="mp3", codec_config=CodecConfig(bit_rate=32000)).apply(WAVE, 16000)
  want = gold["effector"]["mp3"]
  # MP3 is encoded with libsndfile, so the encoder delay is handled and the length
  # matches 2.8. The bit rate maps to libsndfile's quality level only roughly.
  assert list(got.shape) == want["shape"]
  assert float(got.abs().sum()) == pytest.approx(want["abssum"], rel=0.1)
  shapes = [list(c.shape) for c in AudioEffector(effect="volume=2").stream(WAVE, 16000, 3000)]
  assert shapes == gold["effector"]["stream"]
  with pytest.raises(ValueError, match="format"):
    AudioEffector(encoder="libmp3lame")


@pytest.mark.parametrize("key,kwargs,rel", [
    # torchaudio 2.8 went through sox here; libsndfile's mu-law rounds a little differently.
    ("wav_ulaw", dict(format="wav", encoding="ULAW", bits_per_sample=8), 1e-4),
    ("wav_s16", dict(format="wav", encoding="PCM_S", bits_per_sample=16), 1e-5),
    ("flac", dict(format="flac"), 1e-5),
    ("vorbis", dict(format="vorbis"), 2e-3),
    ("ogg", dict(format="ogg"), 2e-3),
])
def test_apply_codec(gold, key, kwargs, rel):
  got = summary(torchaudio.functional.apply_codec(WAVE.t(), 16000, **kwargs))
  want = gold["codec"][key]
  assert got["shape"] == want["shape"] and got["dtype"] == want["dtype"]
  assert got["abssum"] == pytest.approx(want["abssum"], rel=rel)


def test_apply_codec_mp3(gold):
  # sox kept LAME's padding (16704 samples here); libsndfile trims it, so the
  # result lines up with the input.
  got = torchaudio.functional.apply_codec(WAVE.t(), 16000, "mp3")
  assert got.shape == (2, 16000)
  got = torchaudio.functional.apply_codec(WAVE, 16000, "mp3", channels_first=False)
  assert got.shape == (16000, 2)


def _noisy():
  g = torch.Generator().manual_seed(0)
  t = torch.arange(32000) / 16000
  return (0.3 * torch.sin(2 * torch.pi * 440 * t) + 0.2 * torch.sin(2 * torch.pi * 3100 * t)
          + 0.05 * torch.randn(32000, generator=g)).unsqueeze(0)


def _snr(x, y):
  import numpy as np
  a, b = x[0].double().numpy(), y[0].double().numpy()
  best = None
  for d in range(0, 1700):
    m = min(len(a), len(b) - d)
    e = float(((b[d:d + m] - a[:m]) ** 2).sum())
    if best is None or e < best[0]:
      best = (e, m)
  return 10 * float(np.log10(float((a[:best[1]] ** 2).sum()) / max(best[0], 1e-12)))


@pytest.mark.parametrize("key,fmt,kwargs", [
    ("mp3", "mp3", {}), ("mp3_32", "mp3", dict(compression=32)),
    ("mp3_128", "mp3", dict(compression=128)), ("mp3_v0", "mp3", dict(compression=-0.0)),
    ("mp3_v4", "mp3", dict(compression=-4.2)), ("mp3_v9", "mp3", dict(compression=-9)),
    ("ogg", "ogg", {}), ("ogg_0", "ogg", dict(compression=0)),
    ("ogg_6", "ogg", dict(compression=6)), ("ogg_10", "ogg", dict(compression=10)),
])
def test_apply_codec_compression_matches_sox_quality(gold, key, fmt, kwargs):
  # sox read `compression` as an MP3 bit rate or quality and a Vorbis quality;
  # the result should lose as much of the signal as 2.8's did.
  x = _noisy()
  got = _snr(x, torchaudio.functional.apply_codec(x, 16000, fmt, **kwargs))
  assert got == pytest.approx(gold["codec_quality"][key], abs=1.0)
