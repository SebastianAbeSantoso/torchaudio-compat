# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""FFmpeg filter chains on PyAV, and conversions between frames and tensors."""
import fractions

import numpy as np
import torch

import av
import av.filter


def split_chain(desc):
  """Split ``"aresample=8000,volume=0.5"`` into ``[("aresample", "8000"), ("volume", "0.5")]``.

  Only linear chains are supported. A backslash escapes a comma.
  """
  if not desc:
    return []
  if ";" in desc or "[" in desc:
    raise NotImplementedError(
        f"torchaudio-compat supports linear filter chains only, got {desc!r}")
  parts, current, escaped = [], "", False
  for ch in desc:
    if escaped:
      current += ch
      escaped = False
    elif ch == "\\":
      escaped = True
    elif ch == ",":
      parts.append(current)
      current = ""
    else:
      current += ch
  parts.append(current)
  out = []
  for part in parts:
    part = part.strip()
    if not part:
      continue
    name, _, args = part.partition("=")
    out.append((name.strip(), args or None))
  return out


class FilterChain:
  """A linear filter chain between one buffer source and one sink."""

  def __init__(self, desc, kind, params):
    """Build the chain.

    Args:
      desc: FFmpeg filter description, or None for no filtering.
      kind: "audio" or "video".
      params: Source parameters. Audio: format, sample_rate, layout, time_base.
        Video: format, width, height, time_base.
    """
    self.kind = kind
    self.desc = desc
    self.graph = av.filter.Graph()
    if kind == "audio":
      src = self.graph.add_abuffer(format=params["format"], sample_rate=params["sample_rate"],
                                   layout=params["layout"], time_base=params["time_base"])
    else:
      src = self.graph.add_buffer(width=params["width"], height=params["height"],
                                  format=params["format"], time_base=params["time_base"])
    node = src
    for name, args in split_chain(desc):
      nxt = self.graph.add(name, args)
      node.link_to(nxt)
      node = nxt
    sink = self.graph.add("abuffersink" if kind == "audio" else "buffersink")
    node.link_to(sink)
    self.graph.configure()
    self.flushed = False

  def push(self, frame):
    """Push a frame (or None to flush) and return the frames that come out."""
    if frame is None:
      if self.flushed:
        return []
      self.flushed = True
    self.graph.push(frame)
    out = []
    while True:
      try:
        out.append(self.graph.pull())
      except (av.BlockingIOError, av.EOFError):
        break
    return out


def audio_layout(cctx_or_frame):
  layout = cctx_or_frame.layout
  channels = len(layout.channels)
  name = layout.name
  if not name or " channels" in name:
    name = f"{channels}c"
  return name


def audio_frame_to_tensor(frame):
  """Turn an audio frame into a ``[time, channel]`` tensor in the frame's own dtype."""
  arr = frame.to_ndarray()
  channels = len(frame.layout.channels)
  if frame.format.is_planar:
    arr = arr.T
  else:
    arr = arr.reshape(-1, channels)
  return torch.from_numpy(np.ascontiguousarray(arr))


_PACKED_VIDEO = {"rgb24": 3, "bgr24": 3, "rgba": 4, "bgra": 4, "argb": 4, "abgr": 4,
                 "rgb48le": 3, "bgr48le": 3}
_GRAY_VIDEO = {"gray", "gray8", "gray16le"}
_PLANAR_VIDEO = {"yuv444p", "gbrp", "yuv444p10le"}


def video_frame_to_tensor(frame):
  """Turn a video frame into a ``[channel, height, width]`` tensor, as torchaudio 2.8 did.

  yuv420p and nv12 are returned as three full-size planes, with the chroma
  planes repeated 2x2, the way torchaudio 2.8 converted them.
  """
  name = frame.format.name
  if name in _PACKED_VIDEO:
    arr = frame.to_ndarray().transpose(2, 0, 1)
  elif name in _GRAY_VIDEO:
    arr = frame.to_ndarray()[None]
  elif name in _PLANAR_VIDEO:
    arr = frame.to_ndarray()
    if arr.ndim == 3 and arr.shape[-1] == 3 and arr.shape[0] != 3:
      arr = arr.transpose(2, 0, 1)
  elif name in ("yuv420p", "yuvj420p", "nv12"):
    h, w = frame.height, frame.width
    planes = []
    if name == "nv12":
      y = _plane(frame.planes[0], h, w)
      uv = _plane(frame.planes[1], (h + 1) // 2, ((w + 1) // 2) * 2).reshape(
          (h + 1) // 2, (w + 1) // 2, 2)
      chroma = [uv[..., 0], uv[..., 1]]
    else:
      y = _plane(frame.planes[0], h, w)
      chroma = [_plane(frame.planes[i], (h + 1) // 2, (w + 1) // 2) for i in (1, 2)]
    planes.append(y)
    for c in chroma:
      planes.append(np.repeat(np.repeat(c, 2, axis=0), 2, axis=1)[:h, :w])
    arr = np.stack(planes)
  else:
    raise NotImplementedError(f"torchaudio-compat cannot return video in the {name!r} format; "
                              "use rgb24, bgr24, gray, yuv444p or yuv420p")
  return torch.from_numpy(np.ascontiguousarray(arr))


def _plane(plane, height, width):
  buf = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)
  return buf[:height, :width]


def to_fraction(rate):
  if isinstance(rate, fractions.Fraction):
    return rate
  return fractions.Fraction(rate).limit_denominator(1001000)


def seconds(pts, time_base):
  if pts is None or time_base is None:
    return None
  return float(pts * time_base)
