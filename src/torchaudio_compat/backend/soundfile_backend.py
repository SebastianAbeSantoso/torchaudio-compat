# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Stand-in for ``torchaudio.backend.soundfile_backend``: forwards to torchaudio_compat's I/O functions."""

_NAMES = ("info", "load", "save")


def __getattr__(name):
  if name not in _NAMES:
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
  import warnings
  warnings.warn(
      "Torchaudio's I/O functions now support per-call backend dispatch. "
      "Importing backend implementation directly is no longer guaranteed to work. "
      "Please use `backend` keyword with load/save/info function, instead of "
      "calling the underlying implementation directly.",
      stacklevel=2)
  from .. import _io
  return getattr(_io, name)
