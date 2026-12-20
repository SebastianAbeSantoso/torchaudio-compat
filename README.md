# torchaudio-compat

**Unofficial compatibility package for [TorchAudio](https://github.com/pytorch/audio).**
This independent project is not affiliated with or endorsed by Meta or the PyTorch Foundation.

[Installation](#installation) · [Usage](#usage) · [Supported APIs](#supported-apis) · [SoX effects](#sox-effects) · [Configuration](#configuration) · [Limitations](#limitations) · [Testing](#testing) · [License](#license) · [Changelog](https://github.com/SebastianAbeSantoso/torchaudio-compat/blob/main/CHANGELOG.md)

`torchaudio-compat` restores the audio I/O and effects APIs from TorchAudio 2.8
on TorchAudio 2.9 and later. Existing applications can keep `import torchaudio`
and calls such as `torchaudio.info()`, `torchaudio.load()` and `StreamReader`.

## Installation

```bash
python -m pip install torchaudio-compat
```

Requires Python 3.10 or later. Install the package in the same environment as
your application. If Python is already running, **restart the interpreter or
notebook kernel** so the startup hook can run.

Pip installs TorchAudio, SoundFile, PyAV and NumPy as needed. The SoundFile
and PyAV wheels include libsndfile and FFmpeg, so you can use the default
backends without installing TorchCodec or system FFmpeg.

For applications that use `torchaudio.kaldi_io`, install the optional Kaldi dependency.

```bash
python -m pip install "torchaudio-compat[kaldi]"
```

## Usage

The first `import torchaudio` activates the compatibility layer on TorchAudio
2.9 and later. On earlier versions, the original APIs remain in place.

### Read and convert audio

This example prints the metadata for `speech.wav` and saves the first five
seconds as FLAC. By default, `load()` returns a `float32` tensor with shape
`[channels, frames]` and the sample rate in Hz.

```python
import torchaudio

metadata = torchaudio.info("speech.wav")
print(metadata)

waveform, sample_rate = torchaudio.load(
    "speech.wav", num_frames=5 * metadata.sample_rate
)
torchaudio.save("preview.flac", waveform, sample_rate)
```

### Stream audio in chunks

For longer recordings, use `StreamReader` to process one chunk at a time.
At 16 kHz, each full chunk below contains one second of audio. The final
chunk may be shorter.

```python
from torchaudio.io import StreamReader

reader = StreamReader("speech.wav")
reader.add_basic_audio_stream(frames_per_chunk=16000, sample_rate=16000)

for (chunk,) in reader.stream():
    if chunk is not None:
        print(chunk.shape)  # [frames, channels]
```

## Supported APIs

All names below are relative to `torchaudio`.

| Area | API |
| --- | --- |
| Audio files | `info`, `AudioMetaData`, `load`, `save` |
| Backends | `list_audio_backends`, `get_audio_backend`, `set_audio_backend` |
| Legacy modules | `backend.common`, `backend.soundfile_backend`, `backend.sox_io_backend`, `backend.no_backend` |
| Audio and video | `io.StreamReader`, `io.StreamWriter`, `io.CodecConfig`, `io.AudioEffector` |
| SoX effects | `sox_effects.apply_effects_tensor`, `apply_effects_file`, `effect_names`, `init_sox_effects`, `shutdown_sox_effects` |
| Codec simulation | `functional.apply_codec` |
| Utilities | `utils.download_asset`, `kaldi_io` (optional) |

### Formats and sample types

`load()` and `save()` accept paths and file-like objects. When writing to a
file-like object, specify `format=`, for example `format="wav"`. Available
formats depend on the backend and codec. Common formats include WAV, FLAC,
MP3, Ogg Vorbis, Opus, AIFF, SPHERE and AAC/M4A.

Use `normalize=False` to preserve integer samples. The default behavior
follows TorchAudio 2.8's FFmpeg backend.

| Input encoding | Tensor dtype |
| --- | --- |
| Unsigned 8-bit PCM | `torch.uint8` |
| 16-bit PCM, μ-law or A-law | `torch.int16` |
| 24-bit PCM | `torch.int32` with samples shifted left by 8 bits |
| 32-bit integer PCM | `torch.int32` |

WAV output defaults to 16-bit PCM regardless of the input tensor's dtype.
Use `encoding` and `bits_per_sample` to select a different representation.

## SoX effects

Pass each effect and its arguments as a list of strings. This example
resamples `speech.wav` to 16 kHz and reduces the gain by 6 dB.

```python
import torchaudio

waveform, sample_rate = torchaudio.sox_effects.apply_effects_file(
    "speech.wav", [["rate", "16000"], ["gain", "-6"]]
)
torchaudio.save("speech-16k.wav", waveform, sample_rate)
```

Use `apply_effects_tensor()` for audio already in memory.
`torchaudio.sox_effects.effect_names()` lists the available effects.

| Category | Effects |
| --- | --- |
| Gain and dynamics | `compand`, `contrast`, `dcshift`, `dither`, `gain`, `loudness`, `mcompand`, `norm`, `overdrive`, `vol` |
| Filters | `allpass`, `band`, `bandpass`, `bandreject`, `bass`, `biquad`, `deemph`, `equalizer`, `fir`, `firfit`, `highpass`, `hilbert`, `lowpass`, `riaa`, `sinc`, `treble` |
| Channels | `channels`, `divide`, `earwax`, `oops`, `remix`, `swap` |
| Time, pitch and sample rate | `bend`, `downsample`, `pitch`, `rate`, `speed`, `stretch`, `tempo`, `upsample` |
| Delay and modulation | `chorus`, `delay`, `echo`, `echos`, `flanger`, `phaser`, `reverb`, `tremolo` |
| Editing | `fade`, `pad`, `repeat`, `reverse`, `silence`, `trim`, `vad` |
| Analysis and synthesis | `stat`, `stats`, `synth` |

## Configuration

Set environment variables before starting Python.

| Variable | Default | Behavior |
| --- | --- | --- |
| `TORCHAUDIO_COMPAT_AUTO` | `1` | Set to `0` to disable automatic activation. |
| `TORCHAUDIO_COMPAT_PREFER_TORCHCODEC` | `0` | Set to `1` to try TorchCodec first for compatible loads. |

By default, `load()` tries SoundFile, then PyAV, then TorchCodec if available.
Calls with `normalize=False` skip TorchCodec. To change the preference at
runtime, set `torchaudio_compat.config.prefer_torchcodec = True`.

With automatic activation disabled, you can enable the compatibility layer
explicitly in your application.

```python
import torchaudio_compat

torchaudio_compat.install()
```

## Limitations

### Audio backends and codecs

- Select a backend per call with `backend="soundfile"` or `backend="ffmpeg"`
  (PyAV). The deprecated global getter and setter have no effect. Requests
  for `"sox"` or `"sox_io"` issue a warning and use the available backends.
- `info()`, `load()` and `save()` ignore `buffer_size`. The `compression`
  argument to `save()` issues a warning and has no effect.
- For AAC, `info()` reports samples instead of packets. Decoded audio may be
  a few hundred samples shorter because of differences in encoder padding.
- `functional.apply_codec()` uses libsndfile. MP3 output retains the input
  length, and μ-law rounding can differ from SoX. MP3 compression accepts a
  bit rate in kbps or a VBR quality from `-0` to `-9`. Vorbis quality ranges
  from 0 to 10, with negative values treated as 0.

### Streaming and video

- PyAV runs on the CPU. `hw_accel` issues a warning, and `decoder` supports
  only the default FFmpeg decoder. Filter expressions support linear chains
  such as `"aresample=8000,atempo=0.8"`. Labels and branching are unsupported.
- Video chunks are `uint8` tensors shaped `[frames, channels, height, width]`.
  Supported pixel formats are `rgb24`, `bgr24`, `gray`, `yuv444p` and `yuv420p`.
  Scaling and conversion may differ by one or two pixel values across platforms.
- When `StreamReader` drops buffered frames, `pts` reflects the actual chunk
  timestamp. `StreamWriter` MP3 output may include 529 extra leading samples.
- `AudioEffector` uses libsndfile for MP3 and Ogg. The requested bit rate
  maps approximately to a quality level.
- `torchaudio.io.play_audio` and `torchaudio.prototype` are unsupported.

### Effect differences

- `rate` and `speed` use TorchAudio's resampler. `tempo`, `pitch` and downward
  `bend` can produce larger sample differences than filters or gain changes.
- `sinc` supports linear phase only. Options `-M`, `-I` and `-p` raise
  `NotImplementedError`. `stat` and `stats` write to stderr. `stat -freq`
  is unsupported.
- `synth` generates different random noise samples. `synth pluck`, `synth -j`,
  `ladspa`, `noisered` and `noiseprof` raise `NotImplementedError`.

## Testing

The [CI workflow](https://github.com/SebastianAbeSantoso/torchaudio-compat/actions/workflows/test.yml) covers Python 3.10–3.14
on Linux, macOS and Windows. It checks the installed wheel, the startup hook,
TorchAudio 2.8 and 2.9, and environments with and without TorchCodec.

[Reference outputs](https://github.com/SebastianAbeSantoso/torchaudio-compat/tree/main/tests/golden) recorded with TorchAudio
2.8.0 cover audio files, video, effect chains and SoX reports.

| Integration checks | Projects |
| --- | --- |
| [CI](https://github.com/SebastianAbeSantoso/torchaudio-compat/blob/main/tests/test_downstream.py) | pyannote.audio 3.3, SpeechBrain 1.0 |
| [Manual checks](https://github.com/SebastianAbeSantoso/torchaudio-compat/blob/main/scripts/check_downstream.py) | Lhotse 2.0, descript-audiotools 0.7, Silero VAD 6.3 (audio I/O), Open-Unmix 1.3, Vocos 0.1, EnCodec 0.1, torch-audiomentations 0.12 |

From the repository root, run the test suite in a fresh environment.

```bash
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[test]" ruff
python -m pytest -q tests
ruff check .
```

Use a regular install to test the startup hook. Reinstall after editing the source.

## License

`torchaudio-compat` uses the [BSD 2-Clause License](https://github.com/SebastianAbeSantoso/torchaudio-compat/blob/main/LICENSE),
the same license as TorchAudio 2.8.0.

The [NOTICE](https://github.com/SebastianAbeSantoso/torchaudio-compat/blob/main/NOTICE) file retains the original TorchAudio
copyright notice, license terms and disclaimer for the adapted `AudioMetaData`,
SoundFile backend and `download_asset` code.
