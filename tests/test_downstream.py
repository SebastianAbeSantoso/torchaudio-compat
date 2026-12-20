# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Libraries that call the removed API: pyannote.audio 3.3 and SpeechBrain 1.0.

Skipped unless they are installed (the CI "downstream" job installs them).
No models are downloaded; these check the audio loading paths only.
"""
import pytest

from conftest import DATA

WAV = str(DATA / "pcm16_stereo_44k.wav")


def test_pyannote_audio():
  pytest.importorskip("pyannote.audio")
  from pyannote.audio import Audio
  from pyannote.core import Segment
  audio = Audio(sample_rate=16000, mono="downmix")
  waveform, sr = audio(WAV)
  assert sr == 16000 and waveform.shape == (1, 24000)
  waveform, _ = audio.crop(WAV, Segment(0.25, 0.75))
  assert waveform.shape == (1, 8000)
  assert audio.get_duration(WAV) == pytest.approx(1.5)


def test_speechbrain():
  pytest.importorskip("speechbrain")
  from speechbrain.dataio.dataio import read_audio, read_audio_info
  assert read_audio(WAV).shape == (66150, 2)
  assert read_audio({"file": WAV, "start": 100, "stop": 600}).shape == (500, 2)
  assert read_audio_info(WAV).num_frames == 66150
