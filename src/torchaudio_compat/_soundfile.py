# Copyright (c) 2017 Facebook Inc. (Soumith Chintala). BSD 2-Clause License.
# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Read and write audio with soundfile (libsndfile, bundled in its wheels).

Adapted from torchaudio 2.8.0 (torchaudio/_backend/soundfile_backend.py). The
tables of subtypes are copied from there. Two things differ on purpose, so that
results match torchaudio 2.8's default (FFmpeg) backend rather than its
soundfile backend:

- ``load(normalize=False)`` returns integer tensors for every integer format,
  FLAC included: int16 for 16-bit, mu-law and A-law, int32 for 24-bit (shifted
  left by 8 bits, as FFmpeg does) and 32-bit, and uint8 for unsigned 8-bit.
- ``info()`` reports MP3 files with the encoding ``"MP3"``.
"""
import warnings

import numpy as np
import torch

from ._meta import AudioMetaData

try:
  import soundfile
  AVAILABLE = True
except Exception:  # noqa: BLE001 - a broken libsndfile means "not available".
  soundfile = None
  AVAILABLE = False

# Mapping from soundfile subtype to number of bits per sample (from torchaudio 2.8).
_SUBTYPE_TO_BITS_PER_SAMPLE = {
    "PCM_S8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "PCM_U8": 8,
    "FLOAT": 32, "DOUBLE": 64, "ULAW": 8, "ALAW": 8,
    "IMA_ADPCM": 0, "MS_ADPCM": 0, "GSM610": 0, "VOX_ADPCM": 0,
    "G721_32": 0, "G723_24": 0, "G723_40": 0,
    "DWVW_12": 12, "DWVW_16": 16, "DWVW_24": 24, "DWVW_N": 0,
    "DPCM_8": 8, "DPCM_16": 16, "VORBIS": 0,
    "ALAC_16": 16, "ALAC_20": 20, "ALAC_24": 24, "ALAC_32": 32,
    "MPEG_LAYER_I": 0, "MPEG_LAYER_II": 0, "MPEG_LAYER_III": 0, "OPUS": 0,
}

_SUBTYPE_TO_ENCODING = {
    "PCM_S8": "PCM_S", "PCM_16": "PCM_S", "PCM_24": "PCM_S", "PCM_32": "PCM_S",
    "PCM_U8": "PCM_U", "FLOAT": "PCM_F", "DOUBLE": "PCM_F",
    "ULAW": "ULAW", "ALAW": "ALAW", "VORBIS": "VORBIS", "OPUS": "OPUS",
    "MPEG_LAYER_III": "MP3",
}

# Subtypes that load(normalize=False) returns as integers, and how.
_INT_READ = {
    "PCM_S8": "int16", "PCM_16": "int16", "ULAW": "int16", "ALAW": "int16",
    "PCM_24": "int32", "PCM_32": "int32", "PCM_U8": "uint8",
}

# Formats soundfile reads well. MP4/AAC, Opus in WebM, and so on go to PyAV.
_READ_EXTS = {"wav", "flac", "ogg", "oga", "opus", "mp3", "aiff", "aif", "aifc", "au", "snd", "sph",
              "nist", "caf", "w64", "rf64", "voc", "htk", "sd2", "mat", "pvf", "xi", "ircam", "sf",
              "amb", "vorbis"}


def _bits(subtype):
  if subtype not in _SUBTYPE_TO_BITS_PER_SAMPLE:
    warnings.warn(f"The {subtype} subtype is unknown; bits_per_sample is set to 0.", stacklevel=3)
  return _SUBTYPE_TO_BITS_PER_SAMPLE.get(subtype, 0)


def _encoding(fmt, subtype):
  if fmt == "FLAC":
    return "FLAC"
  return _SUBTYPE_TO_ENCODING.get(subtype, "UNKNOWN")


def can_read(uri, format=None):
  """Return whether this backend should try ``uri`` (by format hint or extension)."""
  if not AVAILABLE:
    return False
  ext = (format or _ext(uri) or "").lower()
  return ext in _READ_EXTS or not ext


def _ext(uri):
  if hasattr(uri, "read"):
    return None
  name = str(uri)
  return name.rsplit(".", 1)[-1] if "." in name.rsplit("/", 1)[-1] else None


def info(uri, format=None):
  sinfo = soundfile.info(uri)
  return AudioMetaData(
      sinfo.samplerate, sinfo.frames, sinfo.channels,
      bits_per_sample=_bits(sinfo.subtype), encoding=_encoding(sinfo.format, sinfo.subtype))


def load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, format=None):
  with soundfile.SoundFile(uri, "r") as file_:
    dtype = "float32" if normalize else _INT_READ.get(file_.subtype, "float32")
    if not normalize and file_.subtype == "DOUBLE":
      dtype = "float64"
    read_as = "int16" if dtype == "uint8" else dtype
    frames = file_._prepare_read(frame_offset, None, num_frames)
    waveform = file_.read(frames, read_as, always_2d=True)
    sample_rate = file_.samplerate
  if dtype == "uint8":
    waveform = ((waveform.astype(np.int32) >> 8) + 128).astype(np.uint8)
  waveform = torch.from_numpy(np.ascontiguousarray(waveform))
  if channels_first:
    waveform = waveform.t().contiguous()
  return waveform, sample_rate


def _subtype_for_wav(dtype, encoding, bits_per_sample):
  # Defaults follow torchaudio 2.8's default (FFmpeg) backend: 16-bit PCM.
  if bits_per_sample not in (None, 8, 16, 24, 32, 64):
    raise ValueError(f"Invalid bits_per_sample {bits_per_sample} for WAV encoding.")
  if not encoding:
    if not bits_per_sample:
      return "PCM_16"
    if bits_per_sample == 8:
      return "PCM_U8"
    if bits_per_sample == 64:
      raise ValueError("For WAV signed PCM, 64-bit encoding is not supported.")
    return f"PCM_{bits_per_sample}"
  if encoding == "PCM_S":
    bits_per_sample = bits_per_sample or 16
    if bits_per_sample == 8:
      raise ValueError("For WAV signed PCM, 8-bit encoding is not supported.")
    if bits_per_sample == 64:
      raise ValueError("For WAV signed PCM, 64-bit encoding is not supported.")
    return f"PCM_{bits_per_sample}"
  if encoding == "PCM_U":
    if bits_per_sample in (None, 8):
      return "PCM_U8"
    raise ValueError("For WAV unsigned PCM, only 8-bit encoding is supported.")
  if encoding == "PCM_F":
    if bits_per_sample in (None, 32):
      return "FLOAT"
    if bits_per_sample == 64:
      return "DOUBLE"
    raise ValueError("For WAV float PCM, only 32- and 64-bit encodings are supported.")
  if encoding == "ULAW":
    if bits_per_sample in (None, 8):
      return "ULAW"
    raise ValueError("For WAV PCM mu-law, only 8-bit encoding is supported.")
  if encoding == "ALAW":
    if bits_per_sample in (None, 8):
      return "ALAW"
    raise ValueError("For WAV PCM A-law, only 8-bit encoding is supported.")
  raise ValueError(f"WAV encoding {encoding} is not supported.")


def _subtype_for_sphere(encoding, bits_per_sample):
  if encoding in (None, "PCM_S"):
    return f"PCM_{bits_per_sample}" if bits_per_sample else "PCM_32"
  if encoding in ("PCM_U", "PCM_F"):
    raise ValueError(f"sph does not support {encoding} encoding.")
  if encoding == "ULAW":
    if bits_per_sample in (None, 8):
      return "ULAW"
    raise ValueError("sph only supports 8-bit for mu-law encoding.")
  if encoding == "ALAW":
    return "ALAW"
  raise ValueError(f"sph does not support {encoding}.")


# Formats this backend writes; others go to PyAV.
WRITE_FORMATS = {"wav", "amb", "flac", "ogg", "vorbis", "opus", "mp3", "sph", "nis", "nist"}


def _subtype(dtype, fmt, encoding, bits_per_sample):
  if fmt in ("wav", "amb"):
    return _subtype_for_wav(dtype, encoding, bits_per_sample)
  if fmt == "flac":
    if bits_per_sample not in (None, 16, 24):
      raise ValueError(
          f"FLAC only supports bits_per_sample values of 16 and 24 ({bits_per_sample} specified).")
    return f"PCM_{bits_per_sample or 16}"
  if fmt in ("ogg", "vorbis"):
    if encoding in (None, "vorbis", "VORBIS"):
      return "VORBIS"
    if encoding in ("opus", "OPUS"):
      return "OPUS"
    raise ValueError(f"Unexpected encoding: {encoding}")
  if fmt == "opus":
    return "OPUS"
  if fmt == "mp3":
    return "MPEG_LAYER_III"
  if fmt == "sph":
    return _subtype_for_sphere(encoding, bits_per_sample)
  if fmt in ("nis", "nist"):
    return "PCM_16"
  raise ValueError(f"Unsupported format: {fmt}")


# FFmpeg (torchaudio 2.8's default backend) scales floats by 2**15 or 2**31 and
# rounds; libsndfile scales by 2**15 - 1. Convert here so the files match 2.8's.
_FLOAT_TO_INT = {"PCM_16": 16, "PCM_S8": 16, "PCM_U8": 16, "PCM_24": 32, "PCM_32": 32}


def _float_to_int(data, subtype):
  bits = _FLOAT_TO_INT[subtype]
  scale = float(2 ** (bits - 1))
  x = torch.round(data.to(torch.float64) * scale).clamp(-scale, scale - 1)
  if subtype == "PCM_U8":
    # FFmpeg: u8 = round(x * 128) + 128; written through int16 as (u8 - 128) * 256.
    x = (torch.round(data.to(torch.float64) * 128).clamp(-128, 127)) * 256
  return x.to(torch.int16 if bits == 16 else torch.int32)


_SF_FORMAT = {"wav": "WAV", "amb": "WAV", "flac": "FLAC", "ogg": "OGG", "vorbis": "OGG", "opus": "OGG",
              "mp3": "MP3", "sph": "NIST", "nis": "NIST", "nist": "NIST"}


def save(uri, src, sample_rate, channels_first=True, fmt="wav", encoding=None,
         bits_per_sample=None, options=None):
  if src.ndim != 2:
    raise ValueError(f"Expected 2D Tensor, got {src.ndim}D.")
  subtype = _subtype(src.dtype, fmt, encoding, bits_per_sample)
  if channels_first:
    src = src.t()
  data = src.detach().cpu()
  if data.is_floating_point() and subtype in _FLOAT_TO_INT:
    data = _float_to_int(data, subtype)
  if data.dtype == torch.uint8:
    # libsndfile has no uint8 input; go through int16 so values keep their meaning.
    data = (data.to(torch.int16) - 128) * 256
  elif data.dtype not in (torch.int16, torch.int32, torch.float32, torch.float64):
    data = data.to(torch.float32)
  arr = np.ascontiguousarray(data.numpy())
  soundfile.write(uri, arr, sample_rate, subtype=subtype, format=_SF_FORMAT[fmt], **(options or {}))
