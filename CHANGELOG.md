# Changelog

## 0.3.0 (unreleased)

- 16 more sox effects: `reverb`, `silence`, `vad`, `echo`, `echos`, `compand`,
  `chorus`, `phaser`, `flanger`, `tremolo`, `repeat`, `delay`, `swap`,
  `downsample`, `upsample` and `band`, matching torchaudio 2.8's sox output.
  The tutorial chain with `reverb -w` now works.
- Bare widths for `bandpass`, `bandreject`, `band` and `allpass` are in Hz, as
  in sox (they were read as Q).
- `torchaudio.kaldi_io`, wrapping the `kaldi_io` package as 2.8 did
  (`pip install torchaudio-compat[kaldi]`).

## 0.2.0 (unreleased)

- `torchaudio.io.StreamReader` for audio and video, `StreamWriter`,
  `CodecConfig` and `AudioEffector` on PyAV, with FFmpeg filter chains.
- `torchaudio.functional.apply_codec`.
- Float audio saved as 16-, 24- or 32-bit PCM now rounds like torchaudio 2.8
  (FFmpeg) did; libsndfile was one step off on some samples.
- Saving a non-contiguous tensor with soundfile now works.
- Tests compare torchaudio.io and apply_codec with 44 cases recorded from
  torchaudio 2.8.0, and the golden tests check values more tightly.

## 0.1.0 (unreleased)

- `torchaudio.load`, `save` and `info` with torchaudio 2.8's arguments, on
  soundfile and PyAV (bundled libsndfile and FFmpeg), with no torchcodec or
  system FFmpeg needed. torchcodec is used last, or first with
  `TORCHAUDIO_COMPAT_PREFER_TORCHCODEC=1`.
- `AudioMetaData`, `list_audio_backends`, `get_audio_backend`, `set_audio_backend`.
- `torchaudio.backend.common`, `soundfile_backend`, `sox_io_backend`, `no_backend`.
- `torchaudio.sox_effects` with 27 common effects on `torchaudio.functional`;
  other effects raise `NotImplementedError` naming the effect.
- `torchaudio.utils.download_asset`.
- Startup hook, so `import torchaudio` alone restores the API; does nothing on
  torchaudio older than 2.9. `TORCHAUDIO_COMPAT_AUTO=0` turns it off.
- Tested against saved torchaudio 2.8.0 output on 13 files, with pyannote.audio
  3.3 and SpeechBrain 1.0 running unchanged, on Linux, Windows and macOS with
  Python 3.10 to 3.14 and torchaudio 2.9 to the latest.
- Code style: Google Python style (2-space indents), PEP 257 imperative
  docstrings, American spelling, checked with ruff.
