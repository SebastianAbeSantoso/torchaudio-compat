# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
import json
import pathlib

import pytest
import torch
import torchaudio

import torchaudio_compat

HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"


# On torchaudio < 2.9 the shim stays out of the way; only test_old_torchaudio.py runs.
OLD_TORCHAUDIO = torchaudio_compat._version_tuple(torchaudio.__version__) < (2, 9)


def pytest_collection_modifyitems(config, items):
  if not OLD_TORCHAUDIO:
    return
  skip = pytest.mark.skip(reason="torchaudio < 2.9 has the real API")
  for item in items:
    if "test_old_torchaudio" not in item.nodeid:
      item.add_marker(skip)


@pytest.fixture(scope="session")
def golden():
  return json.loads((HERE / "golden" / "ta28.json").read_text())


def summary(t):
  """Summarize a tensor the same way scripts/record_golden.py does."""
  t64 = t.to(torch.float64)
  return {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
          "sum": float(t64.sum()), "abssum": float(t64.abs().sum()),
          "head": [float(v) for v in t64.flatten()[:6]]}


def assert_close(got, want, rel=1e-4):
  """Check a summary against a recorded one: same shape and dtype, values within ``rel``."""
  assert got["shape"] == want["shape"]
  assert got["dtype"] == want["dtype"]
  scale = max(1.0, abs(want["abssum"]))
  assert abs(got["sum"] - want["sum"]) <= rel * scale
  assert abs(got["abssum"] - want["abssum"]) <= rel * scale
  for a, b in zip(got["head"], want["head"], strict=True):
    assert abs(a - b) <= rel * max(1.0, abs(b))
