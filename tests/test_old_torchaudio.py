# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""On torchaudio older than 2.9 the real API exists and the shim must not touch it."""
import pytest
import torchaudio

import torchaudio_compat
from conftest import DATA, OLD_TORCHAUDIO

pytestmark = pytest.mark.skipif(not OLD_TORCHAUDIO, reason="needs torchaudio < 2.9")


def test_install_does_nothing():
  real_load = torchaudio.load
  assert torchaudio_compat.install() is False
  assert not torchaudio_compat.installed()
  assert torchaudio.load is real_load
  assert torchaudio.load.__module__.startswith("torchaudio")


def test_real_api_still_works():
  waveform, sr = torchaudio.load(str(DATA / "pcm16_mono_16k.wav"))
  assert waveform.shape == (1, 24000) and sr == 16000
