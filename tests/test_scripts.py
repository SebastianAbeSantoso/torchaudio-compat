# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Run scripts written like old torchaudio code, unchanged, in a fresh Python.

They import torchaudio only, so they also check the startup hook. The package
must be installed (not just on sys.path) for the hook to run.
"""
import pathlib
import subprocess
import sys

import pytest

from conftest import DATA

SCRIPTS = sorted((pathlib.Path(__file__).parent / "scripts").glob("*.py"))


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_script(script):
  r = subprocess.run([sys.executable, str(script), str(DATA)], capture_output=True, text=True,
                     check=False, timeout=300)
  assert r.returncode == 0, r.stdout + r.stderr
