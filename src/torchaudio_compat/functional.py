# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""``torchaudio.functional.apply_codec``, which torchaudio 2.9 removed."""
import os
import tempfile
import warnings
from typing import Optional

import torch

from . import _io, _soundfile


def apply_codec(waveform: torch.Tensor, sample_rate: int, format: str, channels_first: bool = True,
                compression: Optional[float] = None, encoding: Optional[str] = None,
                bits_per_sample: Optional[int] = None) -> torch.Tensor:
  """Encode and decode audio with a codec, as a form of augmentation.

  Works as in torchaudio 2.8, which saved and loaded through sox. Defaults
  follow sox: WAV keeps float samples and FLAC uses 24 bits unless told
  otherwise. ``compression`` is ignored.

  Args:
    waveform: Audio, ``[channel, time]`` (or ``[time, channel]`` with
      ``channels_first=False``).
    sample_rate: Sample rate of ``waveform``.
    format: File format, such as ``"wav"``, ``"mp3"``, ``"ogg"``, ``"vorbis"`` or ``"flac"``.
    channels_first: Layout of the input and the result.
    compression: Accepted for compatibility and ignored.
    encoding: Encoding for WAV, such as ``"ULAW"`` or ``"PCM_S"``.
    bits_per_sample: Bit depth for WAV and FLAC.

  Returns:
    The audio after the codec, in the same layout.
  """
  if compression is not None:
    warnings.warn("torchaudio-compat ignores the 'compression' argument of apply_codec.",
                  stacklevel=2)
  fmt = format.lower()
  if waveform.ndim != 2:
    raise ValueError(f"Expected 2D Tensor, got {waveform.ndim}D.")
  if fmt in ("wav", "amb") and encoding is None and bits_per_sample is None \
      and waveform.is_floating_point():
    encoding = "PCM_F"
  if fmt == "flac" and bits_per_sample is None:
    bits_per_sample = 24
  ext = "ogg" if fmt == "vorbis" else fmt
  with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "codec." + ext)
    if _soundfile.AVAILABLE and fmt in _soundfile.WRITE_FORMATS:
      # libsndfile's mu-law and A-law round like sox did; FFmpeg's differ.
      _soundfile.save(path, waveform, sample_rate, channels_first, fmt, encoding,
                      bits_per_sample)
    else:
      _io.save(path, waveform, sample_rate, channels_first, format=ext, encoding=encoding,
               bits_per_sample=bits_per_sample)
    augmented, sr = _io.load(path, channels_first=channels_first)
  if sr != sample_rate:
    import torchaudio.functional as F
    augmented = F.resample(augmented, sr, sample_rate)
  return augmented
