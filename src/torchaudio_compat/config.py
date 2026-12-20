# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Settings for torchaudio-compat.

Each setting can be changed with an environment variable (read when this module
is first imported) or by setting the attribute in code.

prefer_torchcodec (default False)
  load() decodes with soundfile first, then PyAV, and uses torchcodec only for
  files neither can read. Results then match on every machine, and arguments that
  torchcodec ignores (normalize=False, format=) keep working. True tries
  torchcodec first, as torchaudio 2.9+ does; normalize=False calls still skip it.
  Environment: TORCHAUDIO_COMPAT_PREFER_TORCHCODEC=1.

The startup hook can be turned off with TORCHAUDIO_COMPAT_AUTO=0.
"""
import os

_FALSE = ("", "0", "false", "no", "off")


def env_flag(name, default=False):
  """Read an on/off environment variable. "0", "false", "no", and "off" mean off."""
  value = os.environ.get(name)
  if value is None:
    return default
  return value.strip().lower() not in _FALSE


prefer_torchcodec = env_flag("TORCHAUDIO_COMPAT_PREFER_TORCHCODEC")
