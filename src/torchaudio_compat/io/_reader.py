# Copyright (c) 2017 Facebook Inc. (Soumith Chintala). BSD 2-Clause License.
# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""``StreamReader`` (torchaudio 2.8's ``torio.io.StreamingMediaDecoder``) on PyAV.

The dataclasses, ChunkTensor and the ``stream()`` loop are adapted from
torchaudio 2.8.0 (torio/io/_streaming_media_decoder.py).
"""
from __future__ import annotations

import io
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, Iterator, Optional, Tuple, Union

import torch
from torch.utils._pytree import tree_map

import av

from . import _filters


@dataclass
class SourceStream:
  """Metadata of a source stream that is neither audio nor video."""
  media_type: str
  codec: str
  codec_long_name: str
  format: Optional[str]
  bit_rate: Optional[int]
  num_frames: Optional[int]
  bits_per_sample: Optional[int]
  metadata: Dict[str, str]


@dataclass
class SourceAudioStream(SourceStream):
  """Metadata of an audio source stream."""
  sample_rate: float
  num_channels: int


@dataclass
class SourceVideoStream(SourceStream):
  """Metadata of a video source stream."""
  width: int
  height: int
  frame_rate: float


@dataclass
class OutputStream:
  """An output stream configured on a StreamReader."""
  source_index: int
  filter_description: str
  media_type: str
  format: str


@dataclass
class OutputAudioStream(OutputStream):
  """An audio output stream."""
  sample_rate: float
  num_channels: int


@dataclass
class OutputVideoStream(OutputStream):
  """A video output stream."""
  width: int
  height: int
  frame_rate: float


class ChunkTensorBase(torch.Tensor):
  __torch_function__ = torch._C._disabled_torch_function_impl

  @staticmethod
  def __new__(cls, _elem, *_):
    return super().__new__(cls, _elem)

  @classmethod
  def __torch_dispatch__(cls, func, _, args=(), kwargs=None):
    def unwrap(t):
      return t._elem if isinstance(t, cls) else t
    return func(*tree_map(unwrap, args), **tree_map(unwrap, kwargs))


@dataclass
class ChunkTensor(ChunkTensorBase):
  """Decoded frames that behave like a Tensor, with ``pts`` (seconds) of the first frame."""
  _elem: torch.Tensor
  pts: float


def _afilter_desc(sample_rate, fmt, num_channels):
  descs = []
  if sample_rate is not None:
    descs.append(f"aresample={sample_rate}")
  if fmt is not None or num_channels is not None:
    parts = []
    if fmt is not None:
      parts.append(f"sample_fmts={fmt}")
    if num_channels is not None:
      parts.append(f"channel_layouts={num_channels}c")
    descs.append(f"aformat={':'.join(parts)}")
  return ",".join(descs) if descs else None


def _vfilter_desc(frame_rate, width, height, fmt):
  descs = []
  if frame_rate is not None:
    descs.append(f"fps={frame_rate}")
  scales = []
  if width is not None:
    scales.append(f"width={width}")
  if height is not None:
    scales.append(f"height={height}")
  if scales:
    descs.append(f"scale={':'.join(scales)}")
  if fmt is not None:
    descs.append(f"format=pix_fmts={fmt}")
  return ",".join(descs) if descs else None


def _fps_of(desc):
  for name, args in _filters.split_chain(desc):
    if name == "fps" and args:
      value = args.split(":")[0]
      if value.startswith("fps="):
        value = value[4:]
      try:
        return float(_filters.to_fraction(value))
      except (ValueError, ZeroDivisionError):
        return None
  return None


def _bits_per_sample(stream):
  cctx = stream.codec_context
  bits = getattr(cctx, "bits_per_raw_sample", None)
  if bits is None and stream.type == "video" and cctx.format is not None:
    # Older PyAV has no bits_per_raw_sample; FFmpeg sets it from the pixel format.
    try:
      bits = cctx.format.components[0].bits
    except Exception:  # noqa: BLE001
      bits = 0
  return int(bits or 0)


class _Output:
  """One output stream: a filter chain and a buffer of decoded frames."""

  def __init__(self, container, source_index, kind, frames_per_chunk, buffer_chunk_size, desc):
    # Hold the container, not the reader: a cycle would keep the file open until
    # the garbage collector runs, and Windows cannot delete an open file.
    self.container = container
    self.source_index = source_index
    self.kind = kind
    self.frames_per_chunk = frames_per_chunk
    self.buffer_chunk_size = buffer_chunk_size
    self.desc = desc
    self.items = []  # (tensor [n, ...], pts seconds, rate)
    self.count = 0
    self.chain = None
    self.min_pts = None
    self.next_pts = None
    self.warned = False

  def _params(self, frame):
    stream = self.container.streams[self.source_index]
    if self.kind == "audio":
      return {"format": frame.format.name, "sample_rate": frame.sample_rate,
              "layout": _filters.audio_layout(frame), "time_base": frame.time_base or stream.time_base}
    rate = stream.average_rate or stream.guessed_rate
    return {"format": frame.format.name, "width": frame.width, "height": frame.height,
            "time_base": frame.time_base or stream.time_base, "frame_rate": rate}

  def feed(self, frame):
    if self.chain is None:
      self.chain = _filters.FilterChain(self.desc, self.kind, self._params(frame))
    for out in self.chain.push(frame):
      self._add(out)

  def flush(self):
    if self.chain is not None:
      for out in self.chain.push(None):
        self._add(out)

  def reset(self):
    self.items, self.count, self.chain, self.next_pts = [], 0, None, None

  def _add(self, frame):
    pts = _filters.seconds(frame.pts, frame.time_base)
    if self.kind == "audio":
      data = _filters.audio_frame_to_tensor(frame)
      rate = float(frame.sample_rate)
      if pts is None:
        pts = self.next_pts if self.next_pts is not None else 0.0
      self.next_pts = pts + data.shape[0] / rate
      if self.min_pts is not None:
        skip = int(round((self.min_pts - pts) * rate))
        if skip >= data.shape[0]:
          return
        if skip > 0:
          data = data[skip:]
          pts = pts + skip / rate
    else:
      data = _filters.video_frame_to_tensor(frame)[None]
      rate = None
      if pts is None:
        pts = self.next_pts if self.next_pts is not None else 0.0
      if self.min_pts is not None and pts < self.min_pts - 1e-6:
        return
    self.items.append((data, pts, rate))
    self.count += data.shape[0]
    self._drop_old()

  def _drop_old(self):
    # As in torchaudio 2.8: frames are kept in chunks of frames_per_chunk (the
    # last one may be partial), and the oldest whole chunks are dropped once there
    # are more than buffer_chunk_size of them.
    if self.frames_per_chunk < 0 or self.buffer_chunk_size < 0:
      return
    fpc = self.frames_per_chunk
    chunks = -(-self.count // fpc)
    if chunks <= self.buffer_chunk_size:
      return
    if not self.warned:
      warnings.warn("The number of buffered frames exceeded the buffer size. Dropping the old "
                    "frames. To avoid this, you can set a higher buffer_chunk_size value.",
                    stacklevel=4)
      self.warned = True
    excess = (chunks - self.buffer_chunk_size) * fpc
    while excess > 0:
      data, pts, rate = self.items[0]
      if data.shape[0] <= excess:
        self.items.pop(0)
        self.count -= data.shape[0]
        excess -= data.shape[0]
      else:
        self.items[0] = (data[excess:], pts + (excess / rate if rate else 0.0), rate)
        self.count -= excess
        excess = 0

  def ready(self):
    if self.frames_per_chunk < 0:
      return self.count > 0
    return self.count >= self.frames_per_chunk

  def pop(self):
    # As in torchaudio 2.8: return up to frames_per_chunk frames, or None if empty.
    if self.count == 0:
      return None
    n = self.count if self.frames_per_chunk < 0 else min(self.count, self.frames_per_chunk)
    pts = self.items[0][1]
    taken, left = [], n
    while left > 0:
      data, ipts, rate = self.items[0]
      if data.shape[0] <= left:
        taken.append(data)
        self.items.pop(0)
        left -= data.shape[0]
      else:
        taken.append(data[:left])
        offset = left / rate if rate else 0.0
        self.items[0] = (data[left:], ipts + offset, rate)
        left = 0
    self.count -= n
    out = taken[0] if len(taken) == 1 else torch.cat(taken)
    return ChunkTensor(out.contiguous(), pts)


class StreamReader:
  """Fetch and decode audio/video streams chunk by chunk, as torchaudio 2.8 did.

  Args:
    src: A path or URL, a file-like object, or bytes.
    format: Override the input format (for example ``"wav"``, or a device format).
    option: Options for opening the source, passed to FFmpeg.
    buffer_size: Accepted for compatibility and ignored.
  """

  def __init__(self, src: Union[str, Path, BinaryIO, bytes], format: Optional[str] = None,
               option: Optional[Dict[str, str]] = None, buffer_size: int = 4096):
    del buffer_size
    self.src = src
    if isinstance(src, (bytes, bytearray)):
      src = io.BytesIO(src)
    elif not hasattr(src, "read"):
      src = os.path.normpath(str(src)) if "://" not in str(src) else str(src)
    options = dict(option or {})
    if "channels" in options and "ch_layout" not in options:
      # FFmpeg 7 replaced the raw demuxers' "channels" with "ch_layout".
      options["ch_layout"] = f"{options.pop('channels')}c"
    self._container = av.open(src, mode="r", format=format, options=options)
    self._outputs = []
    self._decoders = {}
    self._packets = None
    self._eof = False
    self._default_audio_stream = self._best("audio")
    self._default_video_stream = self._best("video")

  def __del__(self):
    container = getattr(self, "_container", None)
    if container is not None:
      try:
        container.close()
      except Exception:  # noqa: BLE001
        pass

  def _best(self, kind):
    try:
      stream = self._container.streams.best(kind)
    except Exception:  # noqa: BLE001
      return None
    return None if stream is None else stream.index

  @property
  def num_src_streams(self):
    """Number of streams found in the source."""
    return len(self._container.streams)

  @property
  def num_out_streams(self):
    """Number of output streams configured by client code."""
    return len(self._outputs)

  @property
  def default_audio_stream(self):
    """Index of the default audio stream, or None."""
    return self._default_audio_stream

  @property
  def default_video_stream(self):
    """Index of the default video stream, or None."""
    return self._default_video_stream

  def get_metadata(self) -> Dict[str, str]:
    """Return the metadata of the source."""
    return dict(self._container.metadata)

  def get_src_stream_info(self, i: int):
    """Return the metadata of source stream ``i``."""
    stream = self._container.streams[i]
    cctx = stream.codec_context
    codec = getattr(cctx, "codec", None)
    common = {
        "media_type": stream.type,
        "codec": cctx.name if cctx is not None else "",
        "codec_long_name": codec.long_name if codec is not None else "",
        "metadata": dict(stream.metadata),
    }
    if stream.type in ("audio", "video"):
      common.update(
          format=cctx.format.name if cctx.format is not None else None,
          bit_rate=cctx.bit_rate or 0,
          num_frames=stream.frames,
          bits_per_sample=_bits_per_sample(stream))
    if stream.type == "audio":
      return SourceAudioStream(sample_rate=float(cctx.sample_rate),
                               num_channels=len(cctx.layout.channels), **common)
    if stream.type == "video":
      rate = stream.average_rate or stream.guessed_rate or 0
      return SourceVideoStream(width=cctx.width, height=cctx.height,
                               frame_rate=float(rate), **common)
    return SourceStream(format=None, bit_rate=None, num_frames=None, bits_per_sample=None,
                        **common)

  def get_out_stream_info(self, i: int):
    """Return the metadata of output stream ``i``."""
    out = self._outputs[i]
    stream = self._container.streams[out.source_index]
    cctx = stream.codec_context
    desc = out.desc or ("anull" if out.kind == "audio" else "null")
    frame = self._probe(out)
    if out.kind == "audio":
      return OutputAudioStream(source_index=out.source_index, filter_description=desc,
                               media_type="audio", format=frame.format.name,
                               sample_rate=float(frame.sample_rate),
                               num_channels=len(frame.layout.channels))
    rate = _fps_of(out.desc) or float(stream.average_rate or stream.guessed_rate or 0)
    return OutputVideoStream(source_index=out.source_index, filter_description=desc,
                             media_type="video", format=frame.format.name, width=frame.width,
                             height=frame.height, frame_rate=rate if cctx else 0.0)

  def _probe(self, out):
    """Run a blank frame through the output's filters to learn the output format."""
    stream = self._container.streams[out.source_index]
    cctx = stream.codec_context
    if out.kind == "audio":
      fmt = cctx.format.name if cctx.format is not None else "fltp"
      layout = _filters.audio_layout(cctx)
      frame = av.AudioFrame(format=fmt, layout=layout, samples=1024)
      for plane in frame.planes:
        plane.update(bytes(plane.buffer_size))
      frame.sample_rate = cctx.sample_rate
      frame.time_base = stream.time_base
      frame.pts = 0
      params = {"format": fmt, "sample_rate": cctx.sample_rate, "layout": layout,
                "time_base": stream.time_base}
    else:
      fmt = cctx.format.name if cctx.format is not None else "yuv420p"
      frame = av.VideoFrame(cctx.width, cctx.height, fmt)
      frame.time_base = stream.time_base
      frame.pts = 0
      params = {"format": fmt, "width": cctx.width, "height": cctx.height,
                "time_base": stream.time_base,
                "frame_rate": stream.average_rate or stream.guessed_rate}
    chain = _filters.FilterChain(out.desc, out.kind, params)
    # Push a few frames a frame apart: some filters (fps) emit nothing for one frame.
    if out.kind == "audio":
      step = int(round(1024 / (cctx.sample_rate * stream.time_base))) or 1
    else:
      rate = stream.average_rate or stream.guessed_rate or 25
      step = int(round(1 / (rate * stream.time_base))) or 1
    got = []
    for k in range(4):
      frame.pts = k * step
      got += chain.push(frame)
      if got:
        break
    got += chain.push(None)
    if not got:
      raise RuntimeError("Could not determine the output stream format.")
    return got[0]

  def seek(self, timestamp: float, mode: str = "precise"):
    """Seek to ``timestamp`` seconds. ``mode`` is "precise", "key" or "any"."""
    modes = {"key": 0, "any": 1, "precise": 2}
    if mode not in modes:
      raise ValueError(f"The value of mode must be one of {list(modes.keys())}. Found: {mode}")
    self._container.seek(int(timestamp * av.time_base), backward=True, any_frame=(mode == "any"))
    for ctx in self._decoders.values():
      ctx.flush_buffers()
    self._packets = None
    self._eof = False
    for out in self._outputs:
      out.reset()
      out.min_pts = timestamp if mode == "precise" else None

  def add_basic_audio_stream(self, frames_per_chunk: int, buffer_chunk_size: int = 3, *,
                             stream_index: Optional[int] = None, decoder: Optional[str] = None,
                             decoder_option: Optional[Dict[str, str]] = None,
                             format: Optional[str] = "fltp", sample_rate: Optional[int] = None,
                             num_channels: Optional[int] = None):
    """Add an audio output stream, converted to ``format``, ``sample_rate`` and ``num_channels``."""
    self.add_audio_stream(frames_per_chunk, buffer_chunk_size, stream_index=stream_index,
                          decoder=decoder, decoder_option=decoder_option,
                          filter_desc=_afilter_desc(sample_rate, format, num_channels))

  def add_basic_video_stream(self, frames_per_chunk: int, buffer_chunk_size: int = 3, *,
                             stream_index: Optional[int] = None, decoder: Optional[str] = None,
                             decoder_option: Optional[Dict[str, str]] = None,
                             format: Optional[str] = "rgb24", frame_rate: Optional[int] = None,
                             width: Optional[int] = None, height: Optional[int] = None,
                             hw_accel: Optional[str] = None):
    """Add a video output stream, converted to ``format``, ``frame_rate`` and size."""
    self.add_video_stream(frames_per_chunk, buffer_chunk_size, stream_index=stream_index,
                          decoder=decoder, decoder_option=decoder_option,
                          filter_desc=_vfilter_desc(frame_rate, width, height, format),
                          hw_accel=hw_accel)

  def add_audio_stream(self, frames_per_chunk: int, buffer_chunk_size: int = 3, *,
                       stream_index: Optional[int] = None, decoder: Optional[str] = None,
                       decoder_option: Optional[Dict[str, str]] = None,
                       filter_desc: Optional[str] = None):
    """Add an audio output stream, with an optional FFmpeg filter chain."""
    i = self.default_audio_stream if stream_index is None else stream_index
    if i is None:
      raise RuntimeError("There is no audio stream.")
    self._add(i, "audio", frames_per_chunk, buffer_chunk_size, decoder, decoder_option,
              filter_desc)

  def add_video_stream(self, frames_per_chunk: int, buffer_chunk_size: int = 3, *,
                       stream_index: Optional[int] = None, decoder: Optional[str] = None,
                       decoder_option: Optional[Dict[str, str]] = None,
                       filter_desc: Optional[str] = None, hw_accel: Optional[str] = None):
    """Add a video output stream, with an optional FFmpeg filter chain."""
    i = self.default_video_stream if stream_index is None else stream_index
    if i is None:
      raise RuntimeError("There is no video stream.")
    if hw_accel is not None:
      warnings.warn("torchaudio-compat decodes video on the CPU; hw_accel is ignored.",
                    stacklevel=2)
    self._add(i, "video", frames_per_chunk, buffer_chunk_size, decoder, decoder_option,
              filter_desc)

  def _add(self, i, kind, frames_per_chunk, buffer_chunk_size, decoder, decoder_option, desc):
    stream = self._container.streams[i]
    if stream.type != kind:
      raise RuntimeError(f"Stream {i} is not {kind} stream (it is {stream.type}).")
    if frames_per_chunk == 0 or frames_per_chunk < -1:
      raise ValueError(f"frames_per_chunk must be positive or -1, got {frames_per_chunk}")
    self._decoder(i, decoder, decoder_option)
    out = _Output(self._container, i, kind, frames_per_chunk, buffer_chunk_size, desc)
    self._outputs.append(out)
    try:
      self._probe(out)
    except NotImplementedError:
      self._outputs.pop()
      raise
    except Exception as e:  # noqa: BLE001
      self._outputs.pop()
      raise RuntimeError(f"Failed to set up the filter {desc!r}: {e}") from e

  def _decoder(self, i, decoder=None, options=None):
    if i in self._decoders:
      return self._decoders[i]
    stream = self._container.streams[i]
    ctx = stream.codec_context
    if decoder is not None and decoder != ctx.name:
      raise NotImplementedError(
          f"torchaudio-compat uses FFmpeg's default decoder ({ctx.name}); "
          f"choosing {decoder!r} is not supported")
    options = dict(options or {})
    threads = options.pop("threads", None)
    if threads is not None:
      ctx.thread_count = int(threads)
    thread_type = options.pop("thread_type", None)
    if thread_type is not None:
      ctx.thread_type = thread_type.upper()
    if options:
      ctx.options = dict(ctx.options, **options)
    self._decoders[i] = ctx
    return ctx

  def remove_stream(self, i: int):
    """Remove output stream ``i``."""
    self._outputs.pop(i)

  def _sources(self):
    return sorted({out.source_index for out in self._outputs})

  def process_packet(self, timeout: Optional[float] = None, backoff: float = 10.0) -> int:
    """Read and decode one packet. Returns 1 at the end of the source, else 0."""
    del timeout, backoff
    if self._eof:
      return 1
    if self._packets is None:
      self._packets = self._container.demux()
    sources = set(self._sources())
    while True:
      try:
        packet = next(self._packets)
      except StopIteration:
        self._finish()
        return 1
      if packet.stream.index not in sources:
        continue
      self._decode(packet)
      return 0

  def _decode(self, packet):
    index = packet.stream.index
    for frame in self._decoders[index].decode(packet):
      for out in self._outputs:
        if out.source_index == index:
          out.feed(frame)

  def _finish(self):
    for index, ctx in self._decoders.items():
      if index not in self._sources():
        continue
      try:
        frames = ctx.decode(None)
      except (av.EOFError, ValueError):
        frames = []
      for frame in frames:
        for out in self._outputs:
          if out.source_index == index:
            out.feed(frame)
    for out in self._outputs:
      out.flush()
    self._eof = True

  def process_all_packets(self):
    """Process packets until the end of the source."""
    while not self.process_packet():
      pass

  def is_buffer_ready(self) -> bool:
    """Return whether every output stream has at least one chunk."""
    return all(out.ready() for out in self._outputs)

  def pop_chunks(self) -> Tuple[Optional[ChunkTensor]]:
    """Pop one chunk (up to frames_per_chunk frames) from each output; None where one is empty."""
    return [out.pop() for out in self._outputs]

  def fill_buffer(self, timeout: Optional[float] = None, backoff: float = 10.0) -> int:
    """Process packets until every output has a chunk. Returns 1 at the end of the source."""
    while not self.is_buffer_ready():
      if self.process_packet(timeout, backoff):
        return 1
    return 0

  def stream(self, timeout: Optional[float] = None,
             backoff: float = 10.0) -> Iterator[Tuple[Optional[ChunkTensor], ...]]:
    """Yield chunks from every output stream until the source is exhausted."""
    if self.num_out_streams == 0:
      raise RuntimeError("No output stream is configured.")
    while True:
      if self.fill_buffer(timeout, backoff):
        break
      yield self.pop_chunks()
    while True:
      chunks = self.pop_chunks()
      if all(c is None for c in chunks):
        return
      yield chunks
