# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Stand-in for the removed ``torchaudio.backend`` package (deprecated since torchaudio 2.1)."""
from . import common, no_backend, soundfile_backend, sox_io_backend  # noqa: F401

__all__ = []
