# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Unofficial: brings back torchaudio's removed audio I/O API on torchaudio 2.9+.

After ``pip install torchaudio-compat``, old code works unchanged::

  import torchaudio
  waveform, sr = torchaudio.load("speech.wav")
  print(torchaudio.info("speech.wav"))
  torchaudio.sox_effects.apply_effects_tensor(waveform, sr, [["gain", "-6"]])
  reader = torchaudio.io.StreamReader("speech.mp3")

A startup hook calls ``install()`` the first time ``torchaudio`` is imported.
On torchaudio older than 2.9, ``install()`` does nothing.
"""
import sys
import types

from . import config  # noqa: F401
from ._io import get_audio_backend, info, list_audio_backends, load, save, set_audio_backend
from ._meta import AudioMetaData

__version__ = "0.3.0.dev0"

__all__ = ["install", "installed", "AudioMetaData", "info", "load", "save",
           "list_audio_backends", "get_audio_backend", "set_audio_backend"]

_installed = False


def _version_tuple(version):
  parts = []
  for piece in version.split("+")[0].split(".")[:2]:
    digits = "".join(ch for ch in piece if ch.isdigit())
    parts.append(int(digits or 0))
  return tuple(parts)


def installed():
  """Return whether ``install()`` has patched torchaudio."""
  return _installed


def install(force=False):
  """Add the removed names back to ``torchaudio``.

  Does nothing on torchaudio older than 2.9, where the real API still exists,
  unless ``force`` is True. Safe to call more than once.

  Returns:
    True if torchaudio was patched (now or earlier), else False.
  """
  global _installed
  if _installed:
    return True
  import torchaudio
  if not force and _version_tuple(getattr(torchaudio, "__version__", "0")) < (2, 9):
    return False

  from . import _io, backend, functional, io, kaldi_io, sox_effects, utils

  torchaudio.AudioMetaData = AudioMetaData
  torchaudio.info = _io.info
  torchaudio.load = _io.load
  torchaudio.save = _io.save
  torchaudio.list_audio_backends = _io.list_audio_backends
  torchaudio.get_audio_backend = _io.get_audio_backend
  torchaudio.set_audio_backend = _io.set_audio_backend

  # torchaudio.backend.* and torchaudio.sox_effects, for both attribute access
  # and "import torchaudio.backend.soundfile_backend".
  torchaudio.backend = backend
  sys.modules["torchaudio.backend"] = backend
  for name in ("common", "no_backend", "soundfile_backend", "sox_io_backend"):
    module = getattr(backend, name)
    sys.modules[f"torchaudio.backend.{name}"] = module
  torchaudio.sox_effects = sox_effects
  sys.modules["torchaudio.sox_effects"] = sox_effects
  if not hasattr(torchaudio, "kaldi_io"):
    torchaudio.kaldi_io = kaldi_io
    sys.modules["torchaudio.kaldi_io"] = kaldi_io

  # torchaudio.io (StreamReader, StreamWriter, ...) and functional.apply_codec.
  if not hasattr(torchaudio, "io") or not hasattr(torchaudio.io, "StreamReader"):
    torchaudio.io = io
    sys.modules["torchaudio.io"] = io
  import torchaudio.functional as ta_functional
  if not hasattr(ta_functional, "apply_codec"):
    ta_functional.apply_codec = functional.apply_codec

  ta_utils = getattr(torchaudio, "utils", None)
  if ta_utils is None:
    ta_utils = types.ModuleType("torchaudio.utils")
    torchaudio.utils = ta_utils
    sys.modules["torchaudio.utils"] = ta_utils
  if not hasattr(ta_utils, "download_asset"):
    ta_utils.download_asset = utils.download_asset

  _installed = True
  return True
