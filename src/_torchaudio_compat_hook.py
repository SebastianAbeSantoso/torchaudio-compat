# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Startup hook, run from torchaudio_compat.pth when Python starts.

It lives outside the package so that starting Python does not import torch.
It adds an import hook that waits for ``torchaudio``; once torchaudio is
imported, ``torchaudio_compat.install()`` runs. Nothing else is imported early.

Set TORCHAUDIO_COMPAT_AUTO=0 to turn it off.
"""
import importlib.abc
import os
import sys

_WATCHED = "torchaudio"


class _Finder(importlib.abc.MetaPathFinder):

  def find_spec(self, fullname, path, target=None):
    if fullname != _WATCHED:
      return None
    for finder in sys.meta_path:
      if finder is self:
        continue
      find = getattr(finder, "find_spec", None)
      spec = find(fullname, path, target) if find else None
      if spec is not None:
        break
    else:
      return None
    loader = spec.loader
    if loader is None or not hasattr(loader, "exec_module"):
      return spec
    orig = loader.exec_module

    def exec_module(module):
      orig(module)
      if self in sys.meta_path:
        sys.meta_path.remove(self)
      try:
        import torchaudio_compat
        torchaudio_compat.install()
      except Exception as e:  # noqa: BLE001 - never break the user's import.
        import warnings
        warnings.warn(f"torchaudio_compat could not install: {e}", stacklevel=2)

    loader.exec_module = exec_module
    return spec


def _setup():
  if os.environ.get("TORCHAUDIO_COMPAT_AUTO", "1").strip().lower() in ("", "0", "false", "no", "off"):
    return
  if _WATCHED in sys.modules:
    return
  sys.meta_path.insert(0, _Finder())


_setup()
