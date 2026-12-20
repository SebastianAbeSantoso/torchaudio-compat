# Changelog

## 0.4.0 (unreleased)

The first version meant for PyPI.


- 4 more sox effects: `sinc` (low-pass, high-pass, band-pass and band-reject,
  with `-a`, `-b`, `-t` and `-n`), `loudness`, `earwax` and `stretch`. All four
  match torchaudio 2.8's sox output to the 32-bit sample precision.
- 5 more: `biquad`, `fir` (coefficients inline or from a file), `hilbert`,
  `divide` and `oops`, also matching 2.8.
- `sinc`'s minimum and intermediate phase options (`-M`, `-I`, `-p`) raise
  `NotImplementedError`.
- 6 more: `bend`, `firfit`, `mcompand`, `stat`, `stats` and `synth`. Every
  effect that torchaudio 2.8's `apply_effects_tensor` could run now works.
  `stat` and `stats` print sox's report to stderr; `synth`'s noise uses other
  random numbers than sox, and `synth pluck` (which failed in 2.8 too) raises.
- `apply_codec` now uses `compression` as sox did (MP3 bit rate or VBR
  quality, Vorbis quality) instead of ignoring it, and Vorbis defaults to
  quality 3 and MP3 to LAME's default bit rate, as in 2.8. Tested with
  descript-audiotools' MP3 and Ogg presets.
- Tested unchanged on lhotse, descript-audiotools, silero-vad, open-unmix,
  vocos, encodec and torch-audiomentations: every check that passes on 2.8
  passes on the shim.
- `ladspa` and `noisered` still raise `NotImplementedError`: 2.8 could not run
  them either (it had no LADSPA plugins, and raised `RuntimeError` for
  `noisered`).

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
