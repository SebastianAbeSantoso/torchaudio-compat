# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""``torchaudio.functional.apply_codec``, which torchaudio 2.9 removed."""
import math
import os
import tempfile
from typing import Optional

import torch

from . import _io, _soundfile


def apply_codec(waveform: torch.Tensor, sample_rate: int, format: str, channels_first: bool = True,
                compression: Optional[float] = None, encoding: Optional[str] = None,
                bits_per_sample: Optional[int] = None) -> torch.Tensor:
  """Encode and decode audio with a codec, as a form of augmentation.

  Works as in torchaudio 2.8, which saved and loaded through sox. Defaults
  follow sox: WAV keeps float samples, FLAC uses 24 bits and Vorbis quality 3
  unless told otherwise, and MP3 uses LAME's default bit rate.

  Args:
    waveform: Audio, ``[channel, time]`` (or ``[time, channel]`` with
      ``channels_first=False``).
    sample_rate: Sample rate of ``waveform``.
    format: File format, such as ``"wav"``, ``"mp3"``, ``"ogg"``, ``"vorbis"`` or ``"flac"``.
    channels_first: Layout of the input and the result.
    compression: As in sox: for MP3 a bit rate in kbps, or a negative number for
      variable bit rate quality (``-0`` best to ``-9`` smallest); for Vorbis a
      quality from 0 to 10. Ignored for lossless formats.
    encoding: Encoding for WAV, such as ``"ULAW"`` or ``"PCM_S"``.
    bits_per_sample: Bit depth for WAV and FLAC.

  Returns:
    The audio after the codec, in the same layout.
  """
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
      channels = waveform.shape[0] if channels_first else waveform.shape[1]
      _soundfile.save(path, waveform, sample_rate, channels_first, fmt, encoding,
                      bits_per_sample, _sox_compression(fmt, compression, sample_rate, channels))
    else:
      _io.save(path, waveform, sample_rate, channels_first, format=ext, encoding=encoding,
               bits_per_sample=bits_per_sample)
    augmented, sr = _io.load(path, channels_first=channels_first)
  if fmt == "mp3":
    augmented = _drop_mp3_delay(augmented, waveform.shape[-1 if channels_first else 0],
                                channels_first)
  if sr != sample_rate:
    import torchaudio.functional as F
    augmented = F.resample(augmented, sr, sample_rate)
  return augmented


# LAME's bit rates for MPEG-1 (32 kHz and up), MPEG-2 (16 to 24 kHz) and MPEG-2.5.
_MP3_RATES = {
    "mpeg1": (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
    "mpeg2": (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    "mpeg25": (8, 16, 24, 32, 40, 48, 56, 64),
}


def _mp3_rates(sample_rate):
  if sample_rate >= 32000:
    return _MP3_RATES["mpeg1"]
  if sample_rate >= 16000:
    return _MP3_RATES["mpeg2"]
  return _MP3_RATES["mpeg25"]


def _sox_compression(fmt, compression, sample_rate, channels):
  """Turn sox's ``compression`` into libsndfile's options, as close as libsndfile allows."""
  if fmt in ("ogg", "vorbis"):
    quality = 3.0 if compression is None else float(compression)
    # libsndfile's level is 1 - quality / 10; Vorbis quality -1 is out of its reach.
    return {"compression_level": min(max(1.0 - quality / 10.0, 0.0), 1.0)}
  if fmt != "mp3":
    return None
  rates = _mp3_rates(sample_rate)
  if compression is not None and (compression < 0 or math.copysign(1.0, compression) < 0):
    # Variable bit rate quality: -0 is best, -9 smallest, as LAME's -V.
    return {"compression_level": min(abs(float(compression)) / 10.0, 0.99),
            "bitrate_mode": "VARIABLE"}
  if compression is None:
    # LAME's default: constant bit rate at about an 11:1 ratio.
    kbps = sample_rate * channels * 16 / 11 / 1000
  else:
    kbps = float(int(compression))
  kbps = min(rates, key=lambda r: abs(r - kbps))
  level = (rates[-1] - kbps) / (rates[-1] - rates[0])
  return {"compression_level": min(max(level, 0.0), 0.99), "bitrate_mode": "CONSTANT"}


_LAME_DELAY = 576 + 529  # encoder delay plus the decoder's MDCT delay, in samples


def _drop_mp3_delay(audio, length, channels_first):
  """libsndfile keeps LAME's delay for some constant bit rates; line the audio up again."""
  n = audio.shape[-1 if channels_first else 0]
  start = _LAME_DELAY if n >= length + _LAME_DELAY else 0
  if channels_first:
    return audio[..., start:start + length]
  return audio[start:start + length]
