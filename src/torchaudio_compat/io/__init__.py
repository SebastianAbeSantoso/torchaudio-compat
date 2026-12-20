# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Stand-in for ``torchaudio.io``: StreamReader, StreamWriter, CodecConfig, AudioEffector.

Built on PyAV, whose wheels bundle FFmpeg. Filters are given as FFmpeg filter
chains, as in torchaudio 2.8; only linear chains (no ``;`` or ``[labels]``)
are supported.
"""
from ._effector import AudioEffector
from ._reader import StreamReader
from ._writer import CodecConfig, StreamWriter


def play_audio(*args, **kwargs):
  """Not supported: torchaudio 2.8 played audio through FFmpeg devices (macOS only)."""
  raise NotImplementedError("torchaudio-compat does not support play_audio.")


__all__ = ["AudioEffector", "CodecConfig", "StreamReader", "StreamWriter", "play_audio"]
