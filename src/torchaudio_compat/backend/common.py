# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Stand-in for ``torchaudio.backend.common``."""


def __getattr__(name):
  if name == "AudioMetaData":
    import warnings
    warnings.warn("`torchaudio.backend.common.AudioMetaData` has been moved to "
                  "`torchaudio.AudioMetaData`. Please update the import path.", stacklevel=2)
    from .._meta import AudioMetaData
    return AudioMetaData
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
