# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""More sox effects, compared with torchaudio 2.8.0 (tests/golden/ta28_effects.json).

The recording comes from scripts/record_golden_effects.py on torchaudio 2.8.0
with libsox. Effects this package does not support yet must raise a clear error.
"""
import json
import pathlib
import runpy
import sys

import pytest
import torch
import torchaudio

import torchaudio_compat

torchaudio_compat.install()

HERE = pathlib.Path(__file__).parent
GOLD = json.loads((HERE / "golden" / "ta28_effects.json").read_text())["effects"]
# torchaudio 2.8 never offered noisered (or noiseprof) in apply_effects_tensor;
# its error was a RuntimeError, and this package raises NotImplementedError, a subclass.
# The same holds for synth's pluck and for ladspa, which had no plugins in 2.8.
UNSUPPORTED = {"noisered", "synth_pluck", "ladspa"}
# Cases where 2.8 itself raised, and this package raises the same error type.
ERRORS = {"oops_mono": "RuntimeError"}


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
  """Run the recording script with this package, the same way it ran on 2.8."""
  out = tmp_path_factory.mktemp("fx") / "shim.json"
  argv = sys.argv
  sys.argv = ["record_golden_effects.py", str(out)]
  try:
    runpy.run_path(str(HERE.parent / "scripts" / "record_golden_effects.py"), run_name="__main__")
  finally:
    sys.argv = argv
  return json.loads(out.read_text())["effects"]


@pytest.mark.parametrize("key", sorted(k for k in GOLD if k not in UNSUPPORTED | set(ERRORS)))
def test_effect_matches_sox(recorded, key):
  want, got = GOLD[key], recorded[key]
  assert "error" not in got, got
  assert got["sr"] == want["sr"]
  g, w = got["out"], want["out"]
  assert g["shape"] == w["shape"] and g["dtype"] == w["dtype"]
  # sox works in 32-bit integers and floats; this package in float64. The chain
  # also resamples, where sox's resampler differs from torchaudio's.
  # bend's phase vocoder turns tiny FFT rounding differences into small ones in
  # downward bends.
  rel = 1e-3 if key == "tutorial_chain" else 1e-4 if key.startswith("bend") else 1e-5
  assert g["abssum"] == pytest.approx(w["abssum"], rel=rel)
  if key == "tutorial_chain":
    return
  if key.startswith("bend"):
    assert g["max"] == pytest.approx(w["max"], abs=1e-3)
    return
  assert g["sum"] == pytest.approx(w["sum"], rel=1e-4, abs=1e-3)
  assert g["max"] == pytest.approx(w["max"], abs=1e-5)
  assert g["head"] == pytest.approx(w["head"], abs=1e-6)


@pytest.mark.parametrize("key", sorted(UNSUPPORTED))
def test_unsupported_effects_say_so(recorded, key):
  assert GOLD[key]["error"] == "RuntimeError"
  assert recorded[key]["error"] == "NotImplementedError"


@pytest.mark.parametrize("key", sorted(ERRORS))
def test_effect_errors_match_sox(recorded, key):
  assert GOLD[key]["error"] == ERRORS[key]
  assert recorded[key]["error"] == ERRORS[key]


def test_stat_and_stats_print_what_sox_printed(tmp_path):
  want = json.loads((HERE / "golden" / "ta28_stat_text.json").read_text())["text"]
  out = tmp_path / "text.json"
  argv = sys.argv
  sys.argv = ["record_golden_stat_text.py", str(out)]
  try:
    runpy.run_path(str(HERE.parent / "scripts" / "record_golden_stat_text.py"), run_name="__main__")
  finally:
    sys.argv = argv
  got = json.loads(out.read_text())["text"]
  for key in want:
    assert got[key] == want[key], key


def test_effect_names_lists_new_effects():
  names = torchaudio.sox_effects.effect_names()
  for name in ("reverb", "silence", "vad", "echo", "echos", "compand", "chorus", "phaser",
               "flanger", "tremolo", "repeat", "delay", "swap", "band", "sinc", "loudness",
               "earwax", "stretch", "biquad", "fir", "hilbert", "divide", "oops", "firfit",
               "stat", "stats", "synth", "mcompand", "bend"):
    assert name in names


def test_chorus_sine_delays_match_sox():
  # torchaudio 2.8's sox chorus with -s delayed by 0 to depth samples (a sox quirk);
  # these delays were measured on 2.8 with impulses every 2000 samples.
  sr, n = 16000, 70000
  x = torch.zeros(1, n)
  pos = list(range(1000, n - 1000, 2000))
  x[0, pos] = 0.5
  want = {"-t": [851, 855, 859, 863, 867, 871, 875, 879, 883, 887, 891, 895, 899, 903, 907, 911,
                 907, 903, 899, 895, 891, 887, 883, 879, 875, 871, 867, 863, 859, 855, 851, 847,
                 851, 855],
          "-s": [18, 21, 24, 26, 28, 30, 31, 32, 32, 31, 30, 28, 26, 24, 21, 18, 14, 11, 8, 6, 4,
                 2, 1, 912, 912, 1, 2, 4, 6, 8, 11, 14, 18, 21]}
  for shape, delays in want.items():
    y, _ = torchaudio.sox_effects.apply_effects_tensor(
        x, sr, [["chorus", "0.7", "0.9", "55", "0.4", "0.25", "2", shape]])
    got = []
    for p in pos:
      hit = (y[0, p + 1:p + 1999].abs() > 1e-6).nonzero().flatten()
      got.append(int(hit[0]) + 1)
    assert got == delays


def test_silence_rules_match_sox():
  # Lengths measured on torchaudio 2.8 (sox 14.4) for these inputs.
  sr = 16000
  z = lambda n: torch.zeros(n)  # noqa: E731
  o = lambda n: torch.full((n,), 0.5)  # noqa: E731
  cases = [
      ([z(1000), o(5000)], ["1", "0.01", "1%"], 5000),
      ([z(1000), o(5000), z(3000)], ["1", "0.01", "1%"], 8000),
      ([z(1000), o(5000), z(3000)], ["1", "0.01", "1%", "-1", "0.01", "1%"], 5319),
      ([z(1000), o(5000), z(3000), o(2000), z(3000)], ["1", "0.01", "1%", "-1", "0.01", "1%"], 7638),
      ([z(1000), o(5000), z(3000), o(2000)], ["1", "0.01", "1%", "1", "0.01", "1%"], 5319),
      ([o(5000), z(3000), o(2000), z(3000)], ["0", "-1", "0.01", "1%"], 7638),
      ([z(1000), o(5000), z(3000), o(2000), z(3000)],
       ["-l", "1", "0.01", "1%", "-1", "0.02", "1%"], 8278),
      ([z(1000), o(100), z(1000), o(5000)], ["1", "0.01", "1%"], 6100),
  ]
  for parts, args, length in cases:
    y, _ = torchaudio.sox_effects.apply_effects_tensor(torch.cat(parts)[None], sr,
                                                       [["silence"] + args])
    assert y.shape[1] == length, (args, y.shape)


def test_reverb_is_fast_enough():
  import time
  x = torch.rand(2, 16000 * 30) - 0.5
  start = time.perf_counter()
  torchaudio.sox_effects.apply_effects_tensor(x, 16000, [["reverb"]])
  assert time.perf_counter() - start < 30
