# Copyright (c) 2017 Facebook Inc. (Soumith Chintala). BSD 2-Clause License.
# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""``StreamWriter`` and ``CodecConfig`` (torchaudio 2.8's torio encoder) on PyAV.

CodecConfig and the method signatures follow torchaudio 2.8.0
(torio/io/_streaming_media_encoder.py).
"""
import fractions
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, Optional, Union

import numpy as np
import torch

import av

from . import _filters


@dataclass
class CodecConfig:
  """Codec settings for StreamWriter."""
  bit_rate: int = -1
  compression_level: int = -1
  qscale: Optional[int] = None
  gop_size: int = -1
  max_b_frames: int = -1


_DTYPE_FOR_FMT = {"u8": torch.uint8, "s16": torch.int16, "s32": torch.int32, "s64": torch.int64,
                  "flt": torch.float32, "dbl": torch.float64}
_FF_QP2LAMBDA = 118


def _pick_audio_format(codec, wanted, fmt):
  formats = [f.name for f in (codec.audio_formats or [])]
  if wanted is not None:
    if formats and wanted not in formats:
      raise RuntimeError(f"{codec.name} does not support {wanted} format. "
                         f"Supported values are; {', '.join(formats)}")
    return wanted
  if not formats:
    return fmt
  for candidate in (fmt, fmt.rstrip("p"), fmt.rstrip("p") + "p"):
    if candidate in formats:
      return candidate
  return formats[0]


def _pick_video_format(codec, wanted, fmt):
  formats = [f.name for f in (codec.video_formats or [])]
  if wanted is not None:
    if formats and wanted not in formats:
      raise RuntimeError(f"{codec.name} does not support {wanted} format. "
                         f"Supported values are; {', '.join(formats)}")
    return wanted
  if not formats or fmt in formats:
    return fmt
  return "yuv420p" if "yuv420p" in formats else formats[0]


def _apply_codec_config(stream, cfg, options):
  if cfg is None:
    return
  cctx = stream.codec_context
  if cfg.bit_rate > 0:
    cctx.bit_rate = cfg.bit_rate
  if cfg.compression_level != -1:
    options["compression_level"] = str(cfg.compression_level)
  if cfg.qscale is not None:
    options["flags"] = "+qscale"
    options["global_quality"] = str(int(cfg.qscale * _FF_QP2LAMBDA))
  if cfg.gop_size != -1:
    cctx.gop_size = cfg.gop_size
  if cfg.max_b_frames != -1:
    cctx.max_b_frames = cfg.max_b_frames


class _AudioOut:

  def __init__(self, spec):
    self.spec = spec
    self.stream = None
    self.chain = None
    self.samples = 0

  def setup(self, container):
    s = self.spec
    codec_name = s["encoder"] or container.default_audio_codec
    codec = av.codec.Codec(codec_name, "w")
    rate = s["encoder_sample_rate"] or s["sample_rate"]
    if codec.audio_rates and rate not in codec.audio_rates:
      raise RuntimeError(f"{codec.name} does not support sample rate {rate}. "
                         f"Supported values are; {list(codec.audio_rates)}")
    channels = s["encoder_num_channels"] or s["num_channels"]
    layout = {1: "mono", 2: "stereo"}.get(channels, f"{channels}c")
    options = dict(s["encoder_option"] or {})
    if codec_name in ("vorbis", "opus") and "strict" not in options:
      warnings.warn(f'"{codec_name}" encoder is selected. Enabling \'-strict experimental\'.',
                    stacklevel=3)
      options["strict"] = "experimental"
    stream = container.add_stream(codec_name, rate=rate, layout=layout)
    stream.codec_context.format = _pick_audio_format(codec, s["encoder_format"], s["format"])
    _apply_codec_config(stream, s["codec_config"], options)
    if options:
      stream.codec_context.options = options
    self.stream = stream
    in_fmt = s["format"]
    in_layout = {1: "mono", 2: "stereo"}.get(s["num_channels"], f"{s['num_channels']}c")
    if s["filter_desc"]:
      self.chain = _filters.FilterChain(
          s["filter_desc"], "audio",
          {"format": in_fmt, "sample_rate": s["sample_rate"], "layout": in_layout,
           "time_base": fractions.Fraction(1, s["sample_rate"])})
    self.in_layout = in_layout

  def frame(self, chunk, pts):
    s = self.spec
    want = _DTYPE_FOR_FMT[s["format"].rstrip("p")]
    if chunk.dtype != want:
      raise ValueError(f"Expected {want} tensor for format {s['format']!r}, got {chunk.dtype}.")
    if chunk.ndim != 2 or chunk.shape[1] != s["num_channels"]:
      raise ValueError(f"Expected a [time, {s['num_channels']}] tensor, got {list(chunk.shape)}.")
    arr = chunk.detach().cpu().numpy()
    if s["format"].endswith("p"):
      arr = np.ascontiguousarray(arr.T)
    else:
      arr = np.ascontiguousarray(arr.reshape(1, -1))
    frame = av.AudioFrame.from_ndarray(arr, format=s["format"], layout=self.in_layout)
    frame.sample_rate = s["sample_rate"]
    frame.time_base = fractions.Fraction(1, s["sample_rate"])
    if pts is not None:
      self.samples = int(round(pts * s["sample_rate"]))
    frame.pts = self.samples
    self.samples += chunk.shape[0]
    return frame

  def frames(self, chunk, pts):
    frame = self.frame(chunk, pts)
    return self.chain.push(frame) if self.chain else [frame]

  def flush_frames(self):
    return self.chain.push(None) if self.chain else []


class _VideoOut:

  def __init__(self, spec):
    self.spec = spec
    self.stream = None
    self.chain = None
    self.count = 0

  def setup(self, container):
    s = self.spec
    codec_name = s["encoder"] or container.default_video_codec
    codec = av.codec.Codec(codec_name, "w")
    rate = _filters.to_fraction(s["encoder_frame_rate"] or s["frame_rate"])
    stream = container.add_stream(codec_name, rate=rate)
    cctx = stream.codec_context
    cctx.width = s["encoder_width"] or s["width"]
    cctx.height = s["encoder_height"] or s["height"]
    cctx.pix_fmt = _pick_video_format(codec, s["encoder_format"], s["format"])
    cctx.time_base = 1 / rate
    options = dict(s["encoder_option"] or {})
    _apply_codec_config(stream, s["codec_config"], options)
    if options:
      cctx.options = options
    self.stream = stream
    self.rate = _filters.to_fraction(s["frame_rate"])
    if s["filter_desc"]:
      self.chain = _filters.FilterChain(
          s["filter_desc"], "video",
          {"format": s["format"], "width": s["width"], "height": s["height"],
           "time_base": 1 / self.rate})

  def frames(self, chunk, pts):
    s = self.spec
    if chunk.dtype != torch.uint8:
      raise ValueError(f"Expected a uint8 tensor, got {chunk.dtype}.")
    if chunk.ndim != 4:
      raise ValueError(f"Expected a [frames, channels, height, width] tensor, got {list(chunk.shape)}.")
    if pts is not None:
      self.count = int(round(pts * self.rate))
    out = []
    cctx = self.stream.codec_context
    for image in chunk.detach().cpu().numpy():
      if s["format"] in ("gray", "gray8"):
        arr = image[0]
      elif s["format"] in ("yuv444p", "gbrp"):
        arr = image
      else:
        arr = image.transpose(1, 2, 0)
      frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format=s["format"])
      frame.pts = self.count
      frame.time_base = 1 / self.rate
      self.count += 1
      frames = self.chain.push(frame) if self.chain else [frame]
      for f in frames:
        g = f.reformat(width=cctx.width, height=cctx.height, format=cctx.pix_fmt)
        g.pts, g.time_base = f.pts, f.time_base
        out.append(g)
    return out

  def flush_frames(self):
    return self.chain.push(None) if self.chain else []


class StreamWriter:
  """Encode and write audio/video streams chunk by chunk, as torchaudio 2.8 did.

  Args:
    dst: A path, or a file-like object with ``write`` (then ``format`` is needed).
    format: Override the output format (muxer), such as ``"wav"`` or ``"mp4"``.
    buffer_size: Accepted for compatibility and ignored.
  """

  def __init__(self, dst: Union[str, Path, BinaryIO], format: Optional[str] = None,
               buffer_size: int = 4096):
    del buffer_size
    self.dst = dst if hasattr(dst, "write") else str(dst)
    self.format = format
    self._outs = []
    self._metadata = {}
    self._container = None
    self._is_open = False

  def add_audio_stream(self, sample_rate: int, num_channels: int, format: str = "flt", *,
                       encoder: Optional[str] = None,
                       encoder_option: Optional[Dict[str, str]] = None,
                       encoder_sample_rate: Optional[int] = None,
                       encoder_num_channels: Optional[int] = None,
                       encoder_format: Optional[str] = None,
                       codec_config: Optional[CodecConfig] = None,
                       filter_desc: Optional[str] = None):
    """Add an audio stream. Chunks written to it are ``[time, channel]`` tensors in ``format``."""
    if format.rstrip("p") not in _DTYPE_FOR_FMT:
      raise ValueError(f"Unsupported sample format {format!r}.")
    self._outs.append(_AudioOut(dict(
        sample_rate=sample_rate, num_channels=num_channels, format=format, encoder=encoder,
        encoder_option=encoder_option, encoder_sample_rate=encoder_sample_rate,
        encoder_num_channels=encoder_num_channels, encoder_format=encoder_format,
        codec_config=codec_config, filter_desc=filter_desc)))

  def add_video_stream(self, frame_rate: float, width: int, height: int, format: str = "rgb24",
                       *, encoder: Optional[str] = None,
                       encoder_option: Optional[Dict[str, str]] = None,
                       encoder_frame_rate: Optional[float] = None,
                       encoder_width: Optional[int] = None,
                       encoder_height: Optional[int] = None,
                       encoder_format: Optional[str] = None,
                       codec_config: Optional[CodecConfig] = None,
                       filter_desc: Optional[str] = None, hw_accel: Optional[str] = None):
    """Add a video stream. Chunks are ``[frames, channels, height, width]`` uint8 tensors."""
    if hw_accel is not None:
      warnings.warn("torchaudio-compat encodes video on the CPU; hw_accel is ignored.",
                    stacklevel=2)
    self._outs.append(_VideoOut(dict(
        frame_rate=frame_rate, width=width, height=height, format=format, encoder=encoder,
        encoder_option=encoder_option, encoder_frame_rate=encoder_frame_rate,
        encoder_width=encoder_width, encoder_height=encoder_height,
        encoder_format=encoder_format, codec_config=codec_config, filter_desc=filter_desc)))

  def set_metadata(self, metadata: Dict[str, str]):
    """Set file-level metadata, such as ``{"title": "..."}``."""
    self._metadata = dict(metadata)

  def _print_output_stream(self, i: int):
    print(self._outs[i].spec)

  def open(self, option: Optional[Dict[str, str]] = None) -> "StreamWriter":
    """Open the output and set up the encoders. Returns self, for use with ``with``."""
    if self._is_open:
      return self
    if not self._outs:
      raise RuntimeError("No output stream is configured.")
    dst = self.dst
    if isinstance(dst, str) and "://" not in dst:
      dst = os.path.normpath(dst)
    self._container = av.open(dst, mode="w", format=self.format, options=option or {})
    for key, value in self._metadata.items():
      self._container.metadata[key] = value
    for out in self._outs:
      out.setup(self._container)
    self._is_open = True
    self._flushed = False
    return self

  def _check(self, i, kind):
    if not self._is_open:
      raise RuntimeError("Output is not opened. Call open() first.")
    out = self._outs[i]
    if not isinstance(out, kind):
      raise RuntimeError(f"Stream {i} is not {'audio' if kind is _AudioOut else 'video'}.")
    return out

  def _mux(self, out, frames):
    for frame in frames:
      for packet in out.stream.encode(frame):
        self._container.mux(packet)

  def write_audio_chunk(self, i: int, chunk: torch.Tensor, pts: Optional[float] = None):
    """Write a ``[time, channel]`` chunk to audio stream ``i``."""
    out = self._check(i, _AudioOut)
    self._mux(out, out.frames(chunk, pts))

  def write_video_chunk(self, i: int, chunk: torch.Tensor, pts: Optional[float] = None):
    """Write a ``[frames, channels, height, width]`` chunk to video stream ``i``."""
    out = self._check(i, _VideoOut)
    self._mux(out, out.frames(chunk, pts))

  def flush(self):
    """Flush the encoders, writing any frames they still hold."""
    if not self._is_open or self._flushed:
      return
    for out in self._outs:
      rest = out.flush_frames()
      if isinstance(out, _VideoOut):
        cctx = out.stream.codec_context
        converted = []
        for f in rest:
          g = f.reformat(width=cctx.width, height=cctx.height, format=cctx.pix_fmt)
          g.pts, g.time_base = f.pts, f.time_base
          converted.append(g)
        rest = converted
      self._mux(out, rest)
      for packet in out.stream.encode(None):
        self._container.mux(packet)
    self._flushed = True

  def close(self):
    """Close the output."""
    if self._is_open:
      self._container.close()
      self._is_open = False

  def __enter__(self):
    return self

  def __exit__(self, exception_type, exception_value, traceback):
    self.flush()
    self.close()
