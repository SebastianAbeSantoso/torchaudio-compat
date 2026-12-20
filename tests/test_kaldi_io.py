# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""torchaudio.kaldi_io, which wraps the kaldi_io package as torchaudio 2.8 did."""
import numpy as np
import pytest
import torch
import torchaudio

import torchaudio_compat

torchaudio_compat.install()


@pytest.fixture(scope="module")
def kio():
  return pytest.importorskip("kaldi_io")


def test_read_ark_and_scp(kio, tmp_path):
  mats = {"utt1": np.arange(12, dtype=np.float32).reshape(3, 4),
          "utt2": np.ones((2, 4), dtype=np.float32)}
  ark = tmp_path / "feats.ark"
  with open(ark, "wb") as f:
    for key, mat in mats.items():
      kio.write_mat(f, mat, key=key)
  got = dict(torchaudio.kaldi_io.read_mat_ark(str(ark)))
  assert set(got) == set(mats)
  for key, mat in mats.items():
    assert torch.equal(got[key], torch.from_numpy(mat))
  # An scp pointing at offsets inside the ark.
  scp = tmp_path / "feats.scp"
  offsets = []
  with open(ark, "rb") as f:
    data = f.read()
  for key in mats:
    offsets.append((key, data.index(key.encode() + b" ") + len(key) + 1))
  scp.write_text("".join(f"{k} {ark}:{o}\n" for k, o in offsets))
  got = dict(torchaudio.kaldi_io.read_mat_scp(str(scp)))
  for key, mat in mats.items():
    assert torch.equal(got[key], torch.from_numpy(mat))


def test_read_vectors(kio, tmp_path):
  ark = tmp_path / "v.ark"
  with open(ark, "wb") as f:
    kio.write_vec_flt(f, np.array([1.5, 2.5], dtype=np.float32), key="a")
  ((key, vec),) = list(torchaudio.kaldi_io.read_vec_flt_ark(str(ark)))
  assert key == "a" and vec.tolist() == [1.5, 2.5]
  ark = tmp_path / "i.ark"
  with open(ark, "wb") as f:
    kio.write_vec_int(f, np.array([3, 1, 4], dtype=np.int32), key="b")
  ((key, vec),) = list(torchaudio.kaldi_io.read_vec_int_ark(str(ark)))
  assert key == "b" and vec.tolist() == [3, 1, 4] and vec.is_contiguous()
