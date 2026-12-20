# Copyright (c) 2017 Facebook Inc. (Soumith Chintala). BSD 2-Clause License.
# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""``download_asset``, adapted from torchaudio 2.8.0 (torchaudio/utils/download.py)."""
import hashlib
import logging
from os import PathLike
from pathlib import Path
from typing import Union

import torch

_LG = logging.getLogger(__name__)

BASE_URL = "https://download.pytorch.org/torchaudio"


def _get_local_path(key):
  path = Path(torch.hub.get_dir()) / "torchaudio" / Path(key)
  path.parent.mkdir(parents=True, exist_ok=True)
  return path


def _get_hash(path):
  m = hashlib.sha256()
  with open(path, "rb") as file:
    for chunk in iter(lambda: file.read(1 << 20), b""):
      m.update(chunk)
  return m.hexdigest()


def download_asset(key: str, hash: str = "", path: Union[str, PathLike] = "", *,
                   progress: bool = True) -> str:
  """Download a torchaudio tutorial asset, or return the cached copy.

  Args:
    key: The asset identifier, such as
      ``"tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"``.
    hash: SHA256 of the asset. If given, the file is checked against it.
    path: Where to save the file. Defaults to a folder under ``torch.hub.get_dir()``.
    progress: Whether to show a progress bar while downloading.

  Returns:
    The path to the asset on the local file system.
  """
  path = Path(path) if path else _get_local_path(key)
  if path.exists():
    _LG.info("The local file (%s) exists. Skipping the download.", path)
  else:
    _LG.info("Downloading %s to %s", key, path)
    torch.hub.download_url_to_file(f"{BASE_URL}/{key}", str(path), progress=progress)
  if hash:
    digest = _get_hash(path)
    if digest != hash:
      raise ValueError(f"The hash value of the downloaded file ({path}), '{digest}' does not "
                       f"match the provided hash value, '{hash}'.")
  return str(path)
