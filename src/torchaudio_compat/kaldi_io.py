# Copyright (c) 2017 Facebook Inc. (Soumith Chintala). BSD 2-Clause License.
# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Stand-in for ``torchaudio.kaldi_io``, adapted from torchaudio 2.8.0.

Like the original, it is a thin wrapper around the ``kaldi_io`` package
(https://github.com/vesis84/kaldi-io-for-python), which must be installed:
``pip install kaldi_io`` or ``pip install torchaudio-compat[kaldi]``.
"""
from typing import Any, Callable, Iterable, Tuple

import numpy as np
import torch
from torch import Tensor

__all__ = ["read_vec_int_ark", "read_vec_flt_scp", "read_vec_flt_ark", "read_mat_scp",
           "read_mat_ark"]


def _kaldi_io():
  try:
    import kaldi_io
  except ImportError as e:
    raise ImportError("torchaudio.kaldi_io needs the kaldi_io package: "
                      "pip install kaldi_io") from e
  return kaldi_io


def _convert(file_or_fd: Any, fn: Callable, contiguous: bool = False) -> Iterable[Tuple[str, Tensor]]:
  for key, arr in fn(file_or_fd):
    if contiguous:
      arr = np.ascontiguousarray(arr)
    yield key, torch.from_numpy(arr)


def read_vec_int_ark(file_or_fd: Any) -> Iterable[Tuple[str, Tensor]]:
  """Yield (key, int vector) pairs from a Kaldi ark file or stream."""
  # int32 vectors come back strided as (size, value) pairs, so make them contiguous.
  return _convert(file_or_fd, _kaldi_io().read_vec_int_ark, contiguous=True)


def read_vec_flt_scp(file_or_fd: Any) -> Iterable[Tuple[str, Tensor]]:
  """Yield (key, float vector) pairs, reading the files a Kaldi scp lists."""
  return _convert(file_or_fd, _kaldi_io().read_vec_flt_scp)


def read_vec_flt_ark(file_or_fd: Any) -> Iterable[Tuple[str, Tensor]]:
  """Yield (key, float vector) pairs from a Kaldi ark file or stream."""
  return _convert(file_or_fd, _kaldi_io().read_vec_flt_ark)


def read_mat_scp(file_or_fd: Any) -> Iterable[Tuple[str, Tensor]]:
  """Yield (key, float matrix) pairs, reading the files a Kaldi scp lists."""
  return _convert(file_or_fd, _kaldi_io().read_mat_scp)


def read_mat_ark(file_or_fd: Any) -> Iterable[Tuple[str, Tensor]]:
  """Yield (key, float matrix) pairs from a Kaldi ark file or stream."""
  return _convert(file_or_fd, _kaldi_io().read_mat_ark)
