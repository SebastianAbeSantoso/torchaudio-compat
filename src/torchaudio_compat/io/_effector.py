# Copyright (c) 2017 Facebook Inc. (Soumith Chintala). BSD 2-Clause License.
# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""``AudioEffector``, adapted from torchaudio 2.8.0 (torchaudio/io/_effector.py).

It writes the waveform with StreamWriter (applying ``effect`` and, if given,
the codec) and reads it back with StreamReader, as torchaudio 2.8 did.
"""
import io
from typing import Iterator, Optional

import torch
from torch import Tensor

from .. import _soundfile

from ._reader import StreamReader, _afilter_desc
from ._writer import CodecConfig, StreamWriter

_SAMPLE_FMT = {torch.uint8: "u8", torch.int16: "s16", torch.int32: "s32", torch.float32: "flt",
               torch.float64: "dbl"}
_RAW_MUXER = {torch.uint8: "u8", torch.int16: "s16le", torch.int32: "s32le",
              torch.float32: "f32le", torch.float64: "f64le"}


def _sample_fmt(dtype):
  if dtype not in _SAMPLE_FMT:
    raise ValueError(f"Unsupported dtype is provided {dtype}. "
                     f"Supported dtypes are: {_SAMPLE_FMT.keys()}")
  return _SAMPLE_FMT[dtype]


class _NoClose(io.BytesIO):
  """A BytesIO that survives the writer closing it."""

  def close(self):
    pass


def _sndfile_codec(muxer, encoder):
  """Return the libsndfile (format, subtype) to use instead of PyAV, or None.

  PyAV's wheels have only FFmpeg's own Vorbis encoder, which handles stereo
  only, and PyAV leaves LAME's encoder delay out of the MP3 header, which
  shifts decoded audio. libsndfile has neither problem.
  """
  import av
  if not _soundfile.AVAILABLE:
    return None
  if (muxer in ("ogg", "vorbis") and encoder in (None, "vorbis", "libvorbis")
      and "libvorbis" not in av.codecs_available):
    return "OGG", "VORBIS"
  if muxer == "mp3" and encoder in (None, "libmp3lame"):
    return "MP3", "MPEG_LAYER_III"
  return None


def _sndfile_options(codec_config):
  """Map CodecConfig to soundfile's compression_level (0 best, 1 smallest)."""
  if codec_config is None:
    return {}
  # libsndfile refuses a level of exactly 1.0, and its constant bit rate mode pads
  # the end, so use variable bit rate with a matching level.
  if codec_config.qscale is not None:
    level = codec_config.qscale / 9.0
  elif codec_config.bit_rate > 0:
    level = (320000 - codec_config.bit_rate) / (320000 - 32000)
  else:
    return {}
  return {"compression_level": min(max(level, 0.0), 0.99)}


def _encode(src, sample_rate, effect, muxer, encoder, codec_config):
  codec = _sndfile_codec(muxer, encoder)
  if codec is not None:
    # Apply the effect first, then encode with libsndfile.
    if effect:
      raw = _encode(src, sample_rate, effect, _RAW_MUXER[src.dtype], None, None)
      reader = StreamReader(raw, format=_RAW_MUXER[src.dtype],
                            option={"sample_rate": f"{sample_rate}", "channels": f"{src.size(1)}"})
      reader.add_audio_stream(-1, -1)
      reader.process_all_packets()
      (src,) = reader.pop_chunks()
      src = torch.Tensor(src) if src is not None else src
    buffer = io.BytesIO()
    data = src.detach().cpu().to(torch.float32).numpy()
    _soundfile.soundfile.write(buffer, data, sample_rate, format=codec[0], subtype=codec[1],
                               **_sndfile_options(codec_config))
    buffer.seek(0)
    return buffer
  buffer = _NoClose()
  writer = StreamWriter(buffer, format=muxer)
  writer.add_audio_stream(num_channels=src.size(1), sample_rate=sample_rate,
                          format=_sample_fmt(src.dtype), encoder=encoder, filter_desc=effect,
                          codec_config=codec_config)
  with writer.open():
    writer.write_audio_chunk(0, src)
  buffer.seek(0)
  return io.BytesIO(buffer.getvalue())


class AudioEffector:
  """Apply FFmpeg audio filters and/or a codec to a waveform, as torchaudio 2.8 did.

  Args:
    effect: FFmpeg filter chain, such as ``"atempo=0.8,volume=0.5"``.
    format: Container format for applying a codec, such as ``"mp3"`` or ``"ogg"``.
    encoder: Encoder name; needs ``format``.
    codec_config: Codec settings; needs ``format``.
    pad_end: Pad the result with silence to at least the input length.
  """

  def __init__(self, effect: Optional[str] = None, format: Optional[str] = None, *,
               encoder: Optional[str] = None, codec_config: Optional[CodecConfig] = None,
               pad_end: bool = True):
    if format is None and (encoder is not None or codec_config is not None):
      raise ValueError("`encoder` and/or `condec_config` opions are provided without "
                       "`format` option.")
    self.effect = effect
    self.format = format
    self.encoder = encoder
    self.codec_config = codec_config
    self.pad_end = pad_end

  def _get_reader(self, waveform, sample_rate, output_sample_rate, frames_per_chunk=None):
    num_frames, num_channels = waveform.shape
    if self.format is not None:
      muxer, encoder, option = self.format, self.encoder, {}
      if self.format == "mulaw":
        option = {"sample_rate": f"{sample_rate}", "channels": f"{num_channels}"}
    else:
      muxer, encoder = _RAW_MUXER[waveform.dtype], None
      option = {"sample_rate": f"{sample_rate}", "channels": f"{num_channels}"}
    src = _encode(waveform, sample_rate, self.effect, muxer, encoder, self.codec_config)
    output_sr = sample_rate if output_sample_rate is None else output_sample_rate
    filter_desc = _afilter_desc(output_sr, _sample_fmt(waveform.dtype), num_channels)
    if self.pad_end:
      filter_desc = f"{filter_desc},apad=whole_len={num_frames}"
    reader = StreamReader(src, format=muxer, option=option)
    reader.add_audio_stream(frames_per_chunk or -1, -1, filter_desc=filter_desc)
    return reader

  def apply(self, waveform: Tensor, sample_rate: int,
            output_sample_rate: Optional[int] = None) -> Tensor:
    """Apply the effect and codec to a ``[time, channel]`` waveform."""
    if waveform.ndim != 2:
      raise ValueError(f"Expected the input waveform to be 2D. Found: {waveform.ndim}")
    if waveform.numel() == 0:
      return waveform
    reader = self._get_reader(waveform, sample_rate, output_sample_rate)
    reader.process_all_packets()
    (applied,) = reader.pop_chunks()
    return Tensor(applied)

  def stream(self, waveform: Tensor, sample_rate: int, frames_per_chunk: int,
             output_sample_rate: Optional[int] = None) -> Iterator[Tensor]:
    """Apply the effect and codec, yielding ``frames_per_chunk`` frames at a time."""
    if waveform.ndim != 2:
      raise ValueError(f"Expected the input waveform to be 2D. Found: {waveform.ndim}")
    if waveform.numel() == 0:
      return
    reader = self._get_reader(waveform, sample_rate, output_sample_rate, frames_per_chunk)
    for (applied,) in reader.stream():
      yield Tensor(applied)
