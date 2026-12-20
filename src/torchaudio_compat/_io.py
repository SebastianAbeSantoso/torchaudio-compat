# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""``info``, ``load``, ``save`` and the backend functions, with torchaudio 2.8's signatures.

Backends are tried in this order: soundfile, then PyAV, then torchcodec (only if
it imports). ``backend="soundfile"`` picks soundfile and ``backend="ffmpeg"``
picks PyAV, which is FFmpeg. The sox backend no longer exists, so
``backend="sox"`` (or ``"sox_io"``) is served by the others with a warning.
"""
import os
import warnings
from typing import BinaryIO, List, Optional, Tuple, Union

import torch

from . import _pyav, _soundfile, config
from ._meta import AudioMetaData

InputType = Union[BinaryIO, str, os.PathLike]

_torchcodec_ok = None


def _has_torchcodec():
  global _torchcodec_ok
  if _torchcodec_ok is None:
    try:
      from torchcodec.decoders import AudioDecoder  # noqa: F401
      _torchcodec_ok = True
    except Exception:  # noqa: BLE001 - missing FFmpeg libraries raise all sorts of errors.
      _torchcodec_ok = False
  return _torchcodec_ok


def list_audio_backends() -> List[str]:
  """List the available backends: ``"ffmpeg"`` (PyAV) and ``"soundfile"``."""
  names = []
  if _pyav.AVAILABLE:
    names.append("ffmpeg")
  if _soundfile.AVAILABLE:
    names.append("soundfile")
  return names


def get_audio_backend() -> Optional[str]:
  """Return ``None``, as torchaudio 2.8 did with per-call dispatch (deprecated there too)."""
  warnings.warn("With dispatcher enabled, this function is no-op. You can remove the function call.",
                stacklevel=2)
  return None


def set_audio_backend(backend: Optional[str]):  # noqa: ARG001
  """Do nothing, as in torchaudio 2.8 (deprecated there too)."""
  warnings.warn("With dispatcher enabled, this function is no-op. You can remove the function call.",
                stacklevel=2)


def _order(backend, uri, format, write=False):
  """Return the backends to try, as names."""
  if backend in ("sox", "sox_io"):
    warnings.warn(f"The {backend!r} backend is not available in torchaudio 2.9+; "
                  "torchaudio-compat uses soundfile or PyAV instead.", stacklevel=3)
    backend = None
  if backend is not None:
    available = list_audio_backends()
    if backend not in available:
      raise ValueError(f"Unsupported backend '{backend}' specified; "
                       f"please select one of {available} instead.")
    return ["pyav" if backend == "ffmpeg" else "soundfile"]
  names = []
  if config.prefer_torchcodec and not write:
    names.append("torchcodec")
  if _soundfile.AVAILABLE:
    if write or _soundfile.can_read(uri, format):
      names.append("soundfile")
  if _pyav.AVAILABLE:
    names.append("pyav")
  if not write and "torchcodec" not in names:
    names.append("torchcodec")
  return names


def _no_backend(what, uri, errors):
  detail = "; ".join(f"{n}: {type(e).__name__}: {e}" for n, e in errors)
  if not errors:
    detail = "install soundfile or av (pip install soundfile av)"
  return RuntimeError(f"Couldn't {what} {uri!r}. Tried {detail}")


def _rewind(uri):
  if hasattr(uri, "seek"):
    try:
      uri.seek(0)
    except Exception:  # noqa: BLE001
      pass


def info(uri: InputType, format: Optional[str] = None, buffer_size: int = 4096,
         backend: Optional[str] = None) -> AudioMetaData:
  """Get signal information of an audio file, as torchaudio 2.8's ``torchaudio.info`` did."""
  del buffer_size
  errors = []
  for name in _order(backend, uri, format):
    if name == "torchcodec":
      continue
    try:
      if name == "soundfile":
        return _soundfile.info(uri, format)
      return _pyav.info(uri, format)
    except Exception as e:  # noqa: BLE001 - try the next backend.
      errors.append((name, e))
      _rewind(uri)
  raise _no_backend("get info for", uri, errors)


def _load_torchcodec(uri, frame_offset, num_frames, normalize, channels_first, format):
  if not normalize:
    raise ValueError("torchcodec only returns normalized float32 samples")
  from torchaudio._torchcodec import load_with_torchcodec
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    return load_with_torchcodec(uri, frame_offset, num_frames, True, channels_first, format)


def load(uri: InputType, frame_offset: int = 0, num_frames: int = -1, normalize: bool = True,
         channels_first: bool = True, format: Optional[str] = None, buffer_size: int = 4096,
         backend: Optional[str] = None) -> Tuple[torch.Tensor, int]:
  """Load audio data from source, as torchaudio 2.8's ``torchaudio.load`` did.

  Returns a ``float32`` tensor of shape ``[channel, time]`` by default. With
  ``normalize=False``, integer formats come back as integer tensors (int16,
  int32 or uint8), like torchaudio 2.8's default backend.
  """
  del buffer_size
  errors = []
  for name in _order(backend, uri, format):
    try:
      if name == "soundfile":
        return _soundfile.load(uri, frame_offset, num_frames, normalize, channels_first, format)
      if name == "pyav":
        return _pyav.load(uri, frame_offset, num_frames, normalize, channels_first, format)
      if not _has_torchcodec():
        continue
      return _load_torchcodec(uri, frame_offset, num_frames, normalize, channels_first, format)
    except Exception as e:  # noqa: BLE001 - try the next backend.
      errors.append((name, e))
      _rewind(uri)
  raise _no_backend("load", uri, errors)


def _format_of(uri, format):
  if format is not None:
    return format.lower()
  if hasattr(uri, "write"):
    raise RuntimeError("'format' is required when saving to file object.")
  tokens = os.path.basename(os.path.normpath(str(uri))).split(".")[1:]
  if not tokens:
    raise RuntimeError(f"Cannot tell the format of {uri!r}; pass format=.")
  return tokens[-1].lower()


def save(uri: InputType, src: torch.Tensor, sample_rate: int, channels_first: bool = True,
         format: Optional[str] = None, encoding: Optional[str] = None,
         bits_per_sample: Optional[int] = None, buffer_size: int = 4096,
         backend: Optional[str] = None, compression=None) -> None:
  """Save audio data to file, as torchaudio 2.8's ``torchaudio.save`` did.

  WAV defaults to 16-bit signed PCM, like torchaudio 2.8's default backend.
  """
  del buffer_size
  if compression is not None:
    warnings.warn("torchaudio-compat ignores the 'compression' argument.", stacklevel=2)
  fmt = _format_of(uri, format)
  if src.ndim == 1:
    raise ValueError(f"Expected 2D Tensor, got {src.ndim}D.")
  names = _order(backend, uri, fmt, write=True)
  if fmt in ("wav", "amb") and encoding in ("ULAW", "ALAW") and "pyav" in names:
    # FFmpeg's mu-law and A-law encoders round like torchaudio 2.8 did; libsndfile's differ.
    names = ["pyav"] + [n for n in names if n != "pyav"]
  errors = []
  for name in names:
    try:
      if name == "soundfile":
        if fmt not in _soundfile.WRITE_FORMATS:
          errors.append((name, ValueError(f"soundfile cannot write {fmt!r}")))
          continue
        return _soundfile.save(uri, src, sample_rate, channels_first, fmt, encoding,
                               bits_per_sample)
      if (fmt in ("ogg", "vorbis") and _soundfile.AVAILABLE
          and "libvorbis" not in _pyav.av.codecs_available):
        # FFmpeg's own Vorbis encoder is experimental and can drop audio; PyAV
        # wheels lack libvorbis, so write Vorbis with libsndfile instead.
        return _soundfile.save(uri, src, sample_rate, channels_first, fmt, encoding,
                               bits_per_sample)
      return _pyav.save(uri, src, sample_rate, channels_first, fmt, encoding, bits_per_sample)
    except ValueError:
      raise
    except Exception as e:  # noqa: BLE001 - try the next backend.
      errors.append((name, e))
      _rewind(uri)
  raise _no_backend("save", uri, errors)
