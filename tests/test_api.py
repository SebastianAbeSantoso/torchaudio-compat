# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Checks of the restored API surface, the startup hook and the settings."""
import io
import os
import subprocess
import sys
import warnings

import pytest
import torch
import torchaudio

import torchaudio_compat
from conftest import DATA

torchaudio_compat.install()
WAV = str(DATA / "pcm16_stereo_44k.wav")


def _run(code, **env):
  full_env = dict(os.environ, **env)
  return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                        env=full_env, check=False)


def test_hook_installs_on_plain_import():
  r = _run("import torchaudio; print(hasattr(torchaudio, 'info'), torchaudio.list_audio_backends())")
  assert r.returncode == 0, r.stderr
  assert r.stdout.startswith("True")


def test_hook_can_be_turned_off():
  r = _run("import torchaudio; print(hasattr(torchaudio, 'list_audio_backends'))",
           TORCHAUDIO_COMPAT_AUTO="0")
  assert r.returncode == 0, r.stderr
  assert r.stdout.strip() == "False"


def test_hook_does_not_import_torch_at_startup():
  r = _run("import sys; print('torch' in sys.modules)")
  assert r.stdout.strip() == "False"


def test_install_is_idempotent():
  assert torchaudio_compat.install() is True
  assert torchaudio_compat.install() is True
  assert torchaudio_compat.installed()


def test_version_parsing():
  vt = torchaudio_compat._version_tuple
  assert vt("2.8.0+cu128") == (2, 8)
  assert vt("2.11.1") == (2, 11)
  assert vt("2.10.0a0+git123") == (2, 10)
  assert vt("2.9.0.dev20260101") == (2, 9)


def test_names_are_back():
  for name in ("AudioMetaData", "info", "load", "save", "list_audio_backends",
               "get_audio_backend", "set_audio_backend"):
    assert hasattr(torchaudio, name), name
  assert torchaudio.utils.download_asset
  assert torchaudio.functional.apply_codec
  from torchaudio.io import AudioEffector, CodecConfig, StreamReader, StreamWriter  # noqa: F401


def test_backend_functions():
  assert set(torchaudio.list_audio_backends()) == {"ffmpeg", "soundfile"}
  with pytest.warns(UserWarning, match="no-op"):
    assert torchaudio.get_audio_backend() is None
  with pytest.warns(UserWarning, match="no-op"):
    torchaudio.set_audio_backend("soundfile")


def test_backend_argument():
  a, _ = torchaudio.load(WAV, backend="soundfile")
  b, _ = torchaudio.load(WAV, backend="ffmpeg")
  assert torch.allclose(a, b)
  with pytest.warns(UserWarning, match="sox"):
    c, _ = torchaudio.load(WAV, backend="sox")
  assert torch.allclose(a, c)
  with pytest.raises(ValueError, match="Unsupported backend"):
    torchaudio.load(WAV, backend="nope")


def test_old_backend_modules():
  import torchaudio.backend.soundfile_backend as sfb
  import torchaudio.backend.sox_io_backend as sxb
  from torchaudio.backend import no_backend  # noqa: F401
  with pytest.warns(UserWarning, match="per-call backend dispatch"):
    load = sfb.load
  assert load(WAV)[0].shape == (2, 66150)
  with pytest.warns(UserWarning):
    assert sxb.info(WAV).num_channels == 2
  with pytest.warns(UserWarning, match="moved"):
    from torchaudio.backend.common import AudioMetaData
  assert AudioMetaData is torchaudio.AudioMetaData


def test_audiometadata_str():
  m = torchaudio.AudioMetaData(16000, 10, 1, 16, "PCM_S")
  assert str(m) == ("AudioMetaData(sample_rate=16000, num_frames=10, num_channels=1, "
                    "bits_per_sample=16, encoding=PCM_S)")


def test_file_objects():
  with open(WAV, "rb") as f:
    w, sr = torchaudio.load(f)
  assert w.shape == (2, 66150) and sr == 44100
  buf = io.BytesIO()
  torchaudio.save(buf, w, sr, format="wav")
  buf.seek(0)
  assert torchaudio.info(buf).num_frames == 66150
  with pytest.raises(RuntimeError, match="format"):
    torchaudio.save(io.BytesIO(), w, sr)


@pytest.mark.parametrize("ext", ["wav", "flac", "ogg", "opus", "mp3", "m4a"])
@pytest.mark.parametrize("backend", [None, "ffmpeg"])
def test_save_round_trip(tmp_path, ext, backend):
  w = torch.sin(torch.linspace(0, 2000, 16000)).unsqueeze(0).repeat(2, 1) * 0.5
  path = str(tmp_path / f"x.{ext}")
  torchaudio.save(path, w, 16000, backend=backend)
  back, sr = torchaudio.load(path)
  assert sr == 16000 and back.shape[0] == 2
  assert abs(back.shape[1] - 16000) <= 2048  # lossy encoders pad


def test_save_int_tensors(tmp_path):
  w = (torch.rand(1, 800) * 2 - 1)
  for dtype in (torch.int16, torch.int32):
    x = (w * 1000).to(dtype)
    path = str(tmp_path / "i.wav")
    torchaudio.save(path, x, 8000, bits_per_sample=16)
    assert torchaudio.info(path).bits_per_sample == 16


def test_save_rejects_bad_args(tmp_path):
  w = torch.zeros(1, 10)
  with pytest.raises(ValueError):
    torchaudio.save(str(tmp_path / "x.wav"), w, 8000, encoding="PCM_S", bits_per_sample=8)
  with pytest.raises(ValueError):
    torchaudio.save(str(tmp_path / "x.flac"), w, 8000, bits_per_sample=32)


def test_load_missing_file_names_backends():
  with pytest.raises(RuntimeError, match="soundfile"):
    torchaudio.load("does-not-exist.wav")


def test_sox_effects_api():
  se = torchaudio.sox_effects
  se.init_sox_effects()
  se.shutdown_sox_effects()
  assert "gain" in se.effect_names() and "ladspa" not in se.effect_names()
  y, sr = se.apply_effects_file(WAV, [["remix", "-"], ["rate", "16000"]])
  assert y.shape == (1, 24000) and sr == 16000
  y, sr = se.apply_effects_file(WAV, [["gain", "-3"]], normalize=False)
  assert y.dtype == torch.int16
  y, _ = se.apply_effects_tensor(torch.zeros(100, 2), 8000, [["pad", "0", "10s"]],
                                 channels_first=False)
  assert y.shape == (110, 2)


@pytest.mark.parametrize("effect,shape", [
    ([["trim", "=0.5", "-0.25"]], (2, 4000)), ([["trim", "100s", "200s"]], (2, 200)),
    ([["remix", "1-2"]], (1, 16000)), ([["remix", "2", "1"]], (2, 16000)),
    ([["channels", "3"]], (3, 16000)), ([["pad", "100s@0.5"]], (2, 16100)),
    ([["lowpass", "-1", "300"]], (2, 16000)), ([["highpass", "-1", "300"]], (2, 16000)),
    ([["norm"]], (2, 16000)), ([["bass", "5"]], (2, 16000)), ([["treble", "-3"]], (2, 16000)),
    ([["tempo", "1.5"]], (2, 10667)),
    ([["vol", "-6dB"]], (2, 16000)), ([["fade", "t", "0.1"]], (2, 16000)),
])
def test_more_effects(effect, shape):
  w = torch.rand(2, 16000) - 0.5
  y, _ = torchaudio.sox_effects.apply_effects_tensor(w, 16000, effect)
  assert tuple(y.shape) == shape
  assert torch.isfinite(y).all()


def test_speed_alone_changes_only_the_rate():
  # As in torchaudio 2.8: "speed" sets the rate; add "rate" after it to resample.
  w = torch.rand(2, 16000) - 0.5
  y, sr = torchaudio.sox_effects.apply_effects_tensor(w, 16000, [["speed", "2"]])
  assert sr == 32000 and torch.equal(y, w)
  y, sr = torchaudio.sox_effects.apply_effects_tensor(w, 16000, [["speed", "2"], ["rate", "16000"]])
  assert sr == 16000 and y.shape == (2, 8000)


def test_download_asset_uses_cache(tmp_path):
  target = tmp_path / "a.txt"
  target.write_bytes(b"hi")
  assert torchaudio.utils.download_asset("x/a.txt", path=target) == str(target)
  digest = "8f434346648f6b96df89dda901c5176b10a6d83961dd3c1ac88b59b2dc327aa4"
  assert torchaudio.utils.download_asset("x/a.txt", hash=digest, path=target) == str(target)
  with pytest.raises(ValueError, match="hash"):
    torchaudio.utils.download_asset("x/a.txt", hash="0" * 64, path=target)


def test_no_warnings_on_plain_use():
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    torchaudio.info(WAV)
    torchaudio.load(WAV)


def test_prefer_torchcodec_without_torchcodec(monkeypatch):
  monkeypatch.setattr(torchaudio_compat.config, "prefer_torchcodec", True)
  w, _ = torchaudio.load(WAV)
  assert w.shape == (2, 66150)
