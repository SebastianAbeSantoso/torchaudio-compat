# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Read and write audio with PyAV, whose wheels bundle FFmpeg.

This stands in for torchaudio 2.8's FFmpeg backend for the formats soundfile
cannot handle, such as AAC in MP4/M4A, Opus in WebM, and audio tracks of videos.
"""
import numpy as np
import torch

from ._meta import AudioMetaData

try:
  import av
  AVAILABLE = True
except Exception:  # noqa: BLE001 - a broken install means "not available".
  av = None
  AVAILABLE = False

# FFmpeg sample format -> (numpy dtype for normalize=False, scale to [-1, 1]).
_FMT = {
    "u8": ("uint8", None), "s16": ("int16", 32768.0), "s32": ("int32", 2147483648.0),
    "s64": ("int64", 9223372036854775808.0), "flt": ("float32", None), "dbl": ("float64", None),
}

_CODEC_TO_ENCODING = {
    "mp3": "MP3", "mp3float": "MP3", "aac": "AAC", "vorbis": "VORBIS", "opus": "OPUS",
    "flac": "FLAC", "pcm_mulaw": "ULAW", "pcm_alaw": "ALAW", "amr_nb": "AMR_NB",
    "amr_wb": "AMR_WB", "alac": "ALAC",
}


def _encoding(codec):
  if codec in _CODEC_TO_ENCODING:
    return _CODEC_TO_ENCODING[codec]
  if codec.startswith("pcm_"):
    kind = codec[4]
    return {"s": "PCM_S", "u": "PCM_U", "f": "PCM_F"}.get(kind, codec.upper())
  return codec.upper()


def _bits(cctx):
  bits = getattr(cctx, "bits_per_coded_sample", 0) or 0
  if not bits and cctx.name.startswith("pcm_"):
    bits = getattr(cctx, "bits_per_raw_sample", 0) or 0
  if cctx.name == "flac":
    bits = getattr(cctx, "bits_per_raw_sample", 0) or bits
  return int(bits)


def _open(uri, format=None):
  return av.open(uri, mode="r", format=format)


def _decode(container, stream):
  """Decode the whole stream to (array [channels, samples], ffmpeg sample format)."""
  chunks, fmt = [], None
  for frame in container.decode(stream):
    arr = frame.to_ndarray()
    fmt = frame.format.name
    if frame.format.is_planar:
      chunks.append(arr)
    else:
      chunks.append(arr.reshape(-1, len(frame.layout.channels)).T)
  if not chunks:
    channels = stream.codec_context.channels
    return np.zeros((channels, 0), dtype=np.float32), "flt"
  return np.concatenate(chunks, axis=1), fmt.rstrip("p")


def _duration_samples(stream, sample_rate):
  if stream.duration and stream.time_base:
    return int(round(float(stream.duration * stream.time_base) * sample_rate))
  return 0


def info(uri, format=None):
  with _open(uri, format) as container:
    stream = container.streams.audio[0]
    cctx = stream.codec_context
    sample_rate = cctx.sample_rate
    num_frames = _duration_samples(stream, sample_rate)
    if not num_frames:
      data, _ = _decode(container, stream)
      num_frames = data.shape[1]
    return AudioMetaData(sample_rate, num_frames, cctx.channels, _bits(cctx), _encoding(cctx.name))


def load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, format=None):
  with _open(uri, format) as container:
    stream = container.streams.audio[0]
    sample_rate = stream.codec_context.sample_rate
    data, fmt = _decode(container, stream)
    expected = _duration_samples(stream, sample_rate)
  if expected and data.shape[1] > expected:
    # Older FFmpeg keeps the encoder's end padding (AAC); drop it so the length
    # matches info() on every FFmpeg version.
    data = data[:, :expected]
  if frame_offset:
    data = data[:, frame_offset:]
  if num_frames is not None and num_frames >= 0:
    data = data[:, :num_frames]
  dtype, scale = _FMT.get(fmt, ("float32", None))
  if normalize:
    if dtype == "uint8":
      data = (data.astype(np.float32) - 128.0) / 128.0
    elif scale:
      data = data.astype(np.float64) / scale
    data = data.astype(np.float32)
  waveform = torch.from_numpy(np.ascontiguousarray(data))
  if not channels_first:
    waveform = waveform.t().contiguous()
  return waveform, sample_rate


_DTYPE_TO_FMT = {torch.uint8: "u8", torch.int16: "s16", torch.int32: "s32", torch.int64: "s64",
                 torch.float32: "flt", torch.float64: "dbl"}

_MUXER = {"m4a": "mp4", "aac": "adts", "vorbis": "ogg", "opus": "ogg", "oga": "ogg",
          "wma": "asf", "mka": "matroska"}
_ENCODER = {"mp4": "aac", "adts": "aac", "ipod": "aac", "opus": "libopus", "webm": "libopus",
            "mp3": "libmp3lame", "ogg": "libvorbis", "flac": "flac", "wav": "pcm_s16le"}


_WAV_SUBTYPE_TO_CODEC = {"PCM_16": "pcm_s16le", "PCM_24": "pcm_s24le", "PCM_32": "pcm_s32le",
                         "PCM_U8": "pcm_u8", "FLOAT": "pcm_f32le", "DOUBLE": "pcm_f64le",
                         "ULAW": "pcm_mulaw", "ALAW": "pcm_alaw"}


def save(uri, src, sample_rate, channels_first=True, fmt=None, encoding=None,
         bits_per_sample=None):
  if src.ndim != 2:
    raise ValueError(f"Expected 2D Tensor, got {src.ndim}D.")
  if not channels_first:
    src = src.t()
  data = src.detach().cpu()
  if data.dtype not in _DTYPE_TO_FMT:
    data = data.to(torch.float32)
  sample_fmt = _DTYPE_TO_FMT[data.dtype] + "p"
  muxer = _MUXER.get(fmt, fmt)
  num_channels = data.shape[0]
  layout = {1: "mono", 2: "stereo"}.get(num_channels, f"{num_channels}c")
  if muxer in ("wav", "amb"):
    from ._soundfile import _FLOAT_TO_INT, _float_to_int, _subtype_for_wav
    muxer = "wav"
    subtype = _subtype_for_wav(data.dtype, encoding, bits_per_sample)
    codec = _WAV_SUBTYPE_TO_CODEC[subtype]
    # Convert floats here, so rounding is the same on every platform rather than
    # left to FFmpeg's resampler (whose SIMD code rounds differently on arm64).
    target = "PCM_16" if subtype in ("ULAW", "ALAW") else subtype
    if data.is_floating_point() and target in _FLOAT_TO_INT:
      data = _float_to_int(data, target)
      if target == "PCM_U8":
        data = ((data.to(torch.int32) // 256) + 128).to(torch.uint8)
      sample_fmt = _DTYPE_TO_FMT[data.dtype] + "p"
  else:
    codec = "libopus" if fmt == "opus" else _ENCODER.get(muxer)
  with av.open(uri, mode="w", format=muxer) as container:
    codec = codec or container.default_audio_codec
    if codec == "libopus" and "libopus" not in av.codecs_available:
      codec = "opus"
    if codec == "libvorbis" and "libvorbis" not in av.codecs_available:
      codec = "vorbis"
    options = {"strict": "experimental"} if codec in ("vorbis", "opus") else None
    stream = container.add_stream(codec, rate=sample_rate, layout=layout, options=options)
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(data.numpy()), format=sample_fmt,
                                       layout=layout)
    frame.sample_rate = sample_rate
    for packet in stream.encode(frame):
      container.mux(packet)
    for packet in stream.encode(None):
      container.mux(packet)
