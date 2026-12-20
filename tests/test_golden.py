# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Compare against results recorded with torchaudio 2.8.0 (tests/golden/ta28.json).

The recording comes from scripts/record_golden.py run on torchaudio 2.8.0 with
FFmpeg, libsox and soundfile installed. "default" is what 2.8 did with no
``backend=`` argument, which is what old code relied on.
"""
import os
import tempfile

import pytest
import torch
import torchaudio

import torchaudio_compat
from conftest import DATA, assert_close, summary

torchaudio_compat.install()

# The video file is for the StreamReader tests (test_io.py).
FILES = sorted(p.name for p in DATA.iterdir() if p.suffix != ".mp4")
# torchaudio 2.8's FFmpeg reported AAC length as a packet count (66) and kept the
# encoder's end padding; newer FFmpeg drops the padding. Lengths differ, samples match.
AAC = "aac_stereo_44k.m4a"


def _info(path, backend=None):
  m = torchaudio.info(path, backend=backend)
  return {"sample_rate": m.sample_rate, "num_frames": m.num_frames, "num_channels": m.num_channels,
          "bits_per_sample": m.bits_per_sample, "encoding": m.encoding}


@pytest.mark.parametrize("name", FILES)
def test_info(golden, name):
  want = golden["files"][name]["default"]["info"]
  got = _info(str(DATA / name))
  if name == AAC:
    want = dict(want, num_frames=got["num_frames"])
  assert got == want


@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize("case,kwargs", [
    ("load", {}),
    ("load_int", {"normalize": False}),
    ("load_slice", {"frame_offset": 100, "num_frames": 500}),
    ("load_cl", {"channels_first": False}),
])
def test_load(golden, name, case, kwargs):
  want = golden["files"][name]["default"][case]
  waveform, sr = torchaudio.load(str(DATA / name), **kwargs)
  assert sr == golden["files"][name]["default"]["info"]["sample_rate"]
  got = summary(waveform)
  if name == AAC and case != "load_slice":
    axis = 0 if case == "load_cl" else 1
    assert got["shape"][axis] == 67174  # 2.8: 67584, with the encoder padding
    assert got["head"] == pytest.approx(want["head"], abs=1e-6)
    return
  assert_close(got, want)


@pytest.mark.parametrize("name", [n for n in FILES if n != AAC])
def test_ffmpeg_backend_matches_default(golden, name):
  """backend="ffmpeg" (PyAV) gives 2.8's default results too."""
  want = golden["files"][name]["ffmpeg"]["load"]
  waveform, _ = torchaudio.load(str(DATA / name), backend="ffmpeg")
  assert_close(summary(waveform), want)


WAVE = torch.sin(torch.linspace(0, 2000, 16000)).unsqueeze(0).repeat(2, 1) * 0.5
EFFECTS = {
    "gain": [["gain", "-6"]], "vol": [["vol", "0.5"]], "rate": [["rate", "8000"]],
    "speed": [["speed", "1.25"], ["rate", "16000"]], "tempo": [["tempo", "0.8"]],
    "pitch": [["pitch", "300"], ["rate", "16000"]], "channels1": [["channels", "1"]],
    "remix1": [["remix", "1"]], "trim": [["trim", "0.1", "0.5"]], "pad": [["pad", "0.1", "0.2"]],
    "fade": [["fade", "q", "0.2", "1", "0.3"]], "highpass": [["highpass", "300"]],
    "lowpass": [["lowpass", "2000"]], "bandpass": [["bandpass", "1000", "100h"]],
    "equalizer": [["equalizer", "1000", "1q", "5"]], "dither": [["dither"]],
    "reverse": [["reverse"]],
}
# How close each effect gets to sox: exact-ish for gain and filters, looser where
# sox's resampler or WSOLA differ from ours.
TOLERANCE = {"rate": 1e-3, "speed": 1e-3, "tempo": 0.05, "pitch": 0.05, "highpass": 1e-3,
             "fade": 1e-3, "dither": 1e-3}


@pytest.mark.parametrize("key", sorted(EFFECTS))
def test_sox_effects(golden, key):
  want = golden["effects"][key]
  out, sr = torchaudio.sox_effects.apply_effects_tensor(WAVE, 16000, EFFECTS[key])
  assert sr == want["sr"]
  got = summary(out)
  assert got["shape"] == want["out"]["shape"]
  assert got["dtype"] == "float32"
  rel = TOLERANCE.get(key, 1e-4)
  assert got["abssum"] == pytest.approx(want["out"]["abssum"], rel=rel)
  if key not in ("tempo", "pitch", "dither"):
    assert got["sum"] == pytest.approx(want["out"]["sum"], rel=max(rel, 1e-3), abs=0.05)


def test_unsupported_effect_says_which():
  with pytest.raises(NotImplementedError, match="ladspa"):
    torchaudio.sox_effects.apply_effects_tensor(WAVE, 16000, [["ladspa", "cmt", "amp_mono", "1"]])


def test_tutorial_chain_with_reverb(golden):
  want = golden["effects"]["chain"]
  out, sr = torchaudio.sox_effects.apply_effects_tensor(
      WAVE, 16000, [["lowpass", "-1", "300"], ["speed", "0.8"], ["rate", "16000"], ["reverb", "-w"]])
  assert sr == want["sr"]
  got = summary(out)
  assert got["shape"] == want["out"]["shape"]
  assert got["abssum"] == pytest.approx(want["out"]["abssum"], rel=1e-3)


SAVES = [("wav", {}), ("wav", {"encoding": "PCM_S", "bits_per_sample": 16}),
         ("wav", {"encoding": "PCM_F"}), ("flac", {}),
         ("wav", {"encoding": "ULAW", "bits_per_sample": 8})]


@pytest.mark.parametrize("fmt,kwargs", SAVES)
def test_save(golden, fmt, kwargs):
  want = golden["save"][fmt + str(kwargs)]
  with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "x." + fmt)
    torchaudio.save(path, WAVE, 16000, **kwargs)
    m = torchaudio.info(path)
    assert [m.sample_rate, m.num_frames, m.num_channels, m.bits_per_sample, m.encoding] == want["info"]
    assert_close(summary(torchaudio.load(path)[0]), want["back"])
