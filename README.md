# torchaudio-compat

**Unofficial.** Brings back the audio I/O API that torchaudio 2.9 removed, so
old code runs unchanged on torchaudio 2.9 and later, with no torchcodec and no
system FFmpeg needed.

Not made by, endorsed by or affiliated with Meta or the PyTorch Foundation.

## Why

torchaudio 2.9 (late 2025) moved decoding to torchcodec and dropped the rest of
its I/O layer. On a fresh install, code that worked for years now fails:

- `torchaudio.load()` raises `ImportError: TorchCodec is required`, and once
  torchcodec is installed it still needs FFmpeg libraries on the system.
- `torchaudio.info`, `torchaudio.AudioMetaData`, `list_audio_backends`,
  `set_audio_backend` and `get_audio_backend` are gone, so libraries such as
  pyannote.audio 3.x and SpeechBrain 1.0 fail at import or on first use.
- `torchaudio.io` (`StreamReader`, `StreamWriter`, `AudioEffector`),
  `torchaudio.sox_effects`, `functional.apply_codec`, the old
  `torchaudio.backend.*` modules and `torchaudio.utils.download_asset` are gone.
- `load(normalize=False)`, `format=` and `backend=` are ignored.

The only fixes were to pin torchaudio 2.8, which pins torch 2.8 and has no
wheels for Python 3.14, or to rewrite the code.

## Install

```bash
pip install torchaudio-compat
```

That's it. Existing code keeps working:

```python
import torchaudio

print(torchaudio.info("speech.wav"))
waveform, sample_rate = torchaudio.load("speech.wav")
waveform, sample_rate = torchaudio.sox_effects.apply_effects_tensor(
    waveform, sample_rate, [["speed", "1.1"], ["rate", str(sample_rate)], ["gain", "-n"]])
torchaudio.save("out.flac", waveform, sample_rate)
```

A startup hook adds the old names the first time `torchaudio` is imported. It
uses soundfile and PyAV, whose wheels bundle libsndfile and FFmpeg, so nothing
else needs installing. On torchaudio older than 2.9 the hook does nothing, and
installing this package never upgrades torch or torchaudio.

To turn the hook off, set `TORCHAUDIO_COMPAT_AUTO=0` and call
`torchaudio_compat.install()` yourself, or not at all.

## What comes back

| API | Status |
| --- | --- |
| `torchaudio.load` with `frame_offset`, `num_frames`, `normalize`, `channels_first`, `format`, `backend` | Restored |
| `torchaudio.save` with `format`, `encoding`, `bits_per_sample`, `backend` | Restored |
| `torchaudio.info`, `torchaudio.AudioMetaData` | Restored |
| `list_audio_backends`, `get_audio_backend`, `set_audio_backend` | Restored |
| `torchaudio.backend.common`, `soundfile_backend`, `sox_io_backend`, `no_backend` | Restored, with 2.8's deprecation warnings |
| `torchaudio.sox_effects.apply_effects_tensor`, `apply_effects_file`, `effect_names`, `init_sox_effects`, `shutdown_sox_effects` | Every effect 2.8 could run (below) |
| `torchaudio.utils.download_asset` | Restored |
| `torchaudio.io.StreamReader` (audio and video), `StreamWriter`, `CodecConfig`, `AudioEffector` | Restored, on PyAV |
| `torchaudio.functional.apply_codec` | Restored |
| `torchaudio.kaldi_io` | Restored; needs `pip install kaldi_io` (or `torchaudio-compat[kaldi]`), as in 2.8 |
| `io.play_audio` | Not supported (raises) |
| `torchaudio.prototype` | Not planned |

Formats: WAV (all PCM, float, mu-law and A-law), FLAC, Ogg Vorbis, Opus, MP3,
AIFF, SPHERE and the rest of libsndfile, plus AAC/M4A and the other formats FFmpeg
reads, through PyAV. File paths and file-like objects both work.

### sox effects

`allpass`, `band`, `bandpass`, `bandreject`, `bass`, `bend`, `biquad`,
`channels`, `chorus`, `compand`, `contrast`, `dcshift`, `deemph`, `delay`,
`dither`, `divide`, `downsample`, `earwax`, `echo`, `echos`, `equalizer`,
`fade`, `fir`, `firfit`, `flanger`, `gain`, `highpass`, `hilbert`, `loudness`,
`lowpass`, `mcompand`, `norm`, `oops`, `overdrive`, `pad`, `phaser`, `pitch`,
`rate`, `remix`, `repeat`, `reverb`, `reverse`, `riaa`, `silence`, `sinc`,
`speed`, `stat`, `stats`, `stretch`, `swap`, `synth`, `tempo`, `treble`,
`tremolo`, `trim`, `upsample`, `vad`, `vol`.

That is every effect torchaudio 2.8's `apply_effects_tensor` could run.

They take the same arguments as the sox command line. `reverb`, `silence`,
`compand`, `chorus`, `echo`, `echos`, `tremolo`, `sinc`, `loudness`, `earwax`,
`stretch`, `biquad`, `fir`, `firfit`, `hilbert`, `divide`, `oops`,
`mcompand`, `synth` and the simple ones follow sox's own algorithms and match torchaudio
2.8 to about six decimal places, quirks included (for example, sox's
`chorus -s` delays by only 0 to `depth` milliseconds, `echos` feeds each delay
line twice the input of the one before, and `sinc 300-3k` inverts the signal,
as sox's band-pass does). Gain, filters, `vad`, `phaser` and `flanger` match to
four decimal places or better. `rate` and `speed` use torchaudio's resampler
and match to about 0.1%; `tempo` and `pitch` use a WSOLA like sox's and match
within a few percent. `sinc` supports linear phase only, so `-M`, `-I` and `-p`
raise `NotImplementedError`.

`stat` and `stats` print the same report to stderr as sox did (`stat -freq` is
not supported). `bend` matches 2.8 to about six decimal places for upward bends;
in downward bends single samples can be off by up to about 1% of full scale,
because its phase vocoder amplifies FFT rounding differences. `synth` makes the same
tones and sweeps as sox; its noise types (`whitenoise`, `tpdfnoise`,
`pinknoise`, `brownnoise`) have the same level and spectrum but different random
numbers, and `pluck` and `-j` raise `NotImplementedError` (`pluck` also failed
in 2.8). Effects 2.8 listed but could not run, `ladspa` (no plugins were
bundled), `noisered` and `noiseprof`, raise `NotImplementedError` naming the
effect, and `effect_names()` lists only the supported ones.

### torchaudio.io

`StreamReader`, `StreamWriter`, `CodecConfig` and `AudioEffector` keep
torchaudio 2.8's methods and arguments and run on PyAV, which bundles FFmpeg.
`filter_desc` and `effect` take FFmpeg filter chains as before, such as
`"aresample=8000,atempo=0.8"`; only linear chains work (no `;` or `[labels]`).
Video comes back as `[frames, channels, height, width]` uint8 tensors in
`rgb24`, `bgr24`, `gray`, `yuv444p` or `yuv420p` (planes at full size, as in
2.8). Decoding and encoding run on the CPU, so `hw_accel` is ignored with a
warning, and `decoder=` can only name FFmpeg's default decoder.

`AudioEffector` with `format="mp3"` or `"ogg"` encodes through libsndfile,
because PyAV leaves the MP3 encoder delay out of the file header and only has
a stereo-only Vorbis encoder. `CodecConfig`'s bit rate then maps to
libsndfile's quality level, roughly.

## Matching torchaudio 2.8

The tests compare every result with output recorded from torchaudio 2.8.0 on
13 files in 13 formats, a small video and 32 more effect chains
(`tests/golden/ta28.json`, `ta28_io.json` and `ta28_effects.json`, made by the
`scripts/record_golden*.py` scripts). Where 2.8's backends disagreed, this package
follows 2.8's default (FFmpeg) backend, which is what code without
`backend=` got:

- `load(normalize=False)` returns int16 for 16-bit, mu-law and A-law, int32 for
  24-bit (shifted left 8 bits) and 32-bit, and uint8 for unsigned 8-bit,
  for FLAC as well as WAV.
- `save()` writes 16-bit PCM WAV by default, whatever the tensor's dtype.
- `info()` reports MP3 files as `"MP3"`.

Known differences:

- AAC: 2.8's `info()` reported the number of AAC packets as `num_frames`, and
  `load()` kept the encoder's end padding. Here `num_frames` is the sample
  count, and loads are a few hundred samples shorter; the samples themselves
  match.
- Video scaling and pixel-format changes go through a newer swscale than 2.8's
  FFmpeg 6.1, so a few pixel values move by a step or two.
- `StreamReader` buffers: when old frames are dropped (`buffer_chunk_size`),
  2.8 kept reporting `pts` as if nothing was dropped; here `pts` is the real
  time of the chunk.
- `StreamWriter` MP3 files can decode with 529 extra samples of encoder delay at
  the start, because newer PyAV does not write LAME's delay into the header.
- Video pixel values can differ by a step or two between Linux, macOS and
  Windows, as they did in 2.8, because swscale rounds differently per platform.
- `apply_codec` went through sox in 2.8; here it goes through libsndfile, so
  mu-law rounds slightly differently and MP3 output keeps the input length
  (sox kept LAME's 1105-sample delay at the start). `compression` works as in
  sox (MP3 bit rate in kbps, or `-0` to `-9` for variable bit rate; Vorbis
  quality 0 to 10) and loses about as much of the signal as 2.8 did, within
  1 dB; Vorbis quality below 0 is treated as 0.
- `backend="sox"` is served by soundfile or PyAV, with a warning.
- `load`'s `buffer_size` and `save`'s `compression` are accepted and ignored.

## Tested with

These projects run unchanged on torchaudio 2.11 with this package, with the same
results as on torchaudio 2.8 wherever their code worked there:

- pyannote.audio 3.3 and SpeechBrain 1.0 (`tests/test_downstream.py`, in CI)
- lhotse 2.0, descript-audiotools 0.7, silero-vad 6.3 (audio I/O), open-unmix
  1.3, vocos 0.1, encodec 0.1 and torch-audiomentations 0.12
  (`scripts/check_downstream.py`, run by hand)

Without this package, 3 of the 32 checks in `scripts/check_downstream.py` pass
on torchaudio 2.11.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `TORCHAUDIO_COMPAT_AUTO` | on | Set to `0` to turn off the startup hook. |
| `TORCHAUDIO_COMPAT_PREFER_TORCHCODEC` (or `torchaudio_compat.config.prefer_torchcodec`) | off | Off: `load()` decodes with soundfile, then PyAV, and uses torchcodec only for files neither reads, so results are the same on every machine. On: tries torchcodec first, as torchaudio 2.9+ does (calls with `normalize=False` still skip it). |

## Development

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install ".[test]"   # a regular install, so the startup hook is in place
pytest -q tests
ruff check .
```

The scripts in `tests/scripts` import only `torchaudio`, so they also check the
startup hook. Reinstall after changing the code.

To re-record the golden file, use an environment with torchaudio 2.8.0,
libsox and FFmpeg:

```bash
python scripts/record_golden.py tests/data tests/golden/ta28.json
```

## License

BSD 2-Clause. Parts are adapted from torchaudio 2.8.0, also BSD 2-Clause; see
[NOTICE](NOTICE).
