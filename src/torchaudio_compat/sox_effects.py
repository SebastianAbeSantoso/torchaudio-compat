# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""Stand-in for ``torchaudio.sox_effects``, built on ``torchaudio.functional``.

libsox is no longer part of torchaudio, so this module re-implements the effects
that most code uses. Each effect takes the same arguments as the sox command
line. Results follow sox closely but are not bit-identical: rate changes use
``torchaudio.functional.resample``, and tempo and pitch use a simple WSOLA like
sox's. Any other effect raises ``NotImplementedError`` naming it.
``effect_names()`` lists the supported effects.
"""
import math
import re
from typing import List, Optional, Tuple

import torch

__all__ = ["init_sox_effects", "shutdown_sox_effects", "effect_names",
           "apply_effects_tensor", "apply_effects_file"]


def init_sox_effects():
  """Do nothing. Kept for old code; there is no libsox to set up."""


def shutdown_sox_effects():
  """Do nothing. Kept for old code; there is no libsox to shut down."""


# ---------------------------------------------------------------------------
# Argument parsing, following the sox manual.


def _num(text):
  try:
    return float(text)
  except ValueError:
    raise ValueError(f"Expected a number, got {text!r}") from None


def _freq(text):
  text = str(text).strip().lower()
  if text.endswith("k"):
    return _num(text[:-1]) * 1000
  return _num(text)


def _time_samples(text, sr):
  """Parse a sox time like ``0.5``, ``1:30.2`` or ``8000s`` into samples."""
  text = str(text).strip()
  if text.endswith("s"):
    return int(_num(text[:-1]))
  seconds = 0.0
  for part in text.split(":"):
    seconds = seconds * 60 + _num(part or "0")
  return int(round(seconds * sr))


def _position(text, sr, length, last=0):
  """Parse a sox position: ``=t`` is absolute, ``-t`` counts from the end, else after ``last``."""
  text = str(text).strip()
  if text.startswith("="):
    return _time_samples(text[1:], sr)
  if text.startswith("-"):
    return length - _time_samples(text[1:], sr)
  if text.startswith("+"):
    text = text[1:]
  return last + _time_samples(text, sr)


def _q_from_width(text, freq, default_q=0.707, bare="q"):
  """Turn a sox width (``1q``, ``100h``, ``0.5k``, ``1o``) into Q.

  A bare number means ``bare``: Hz for band, bandpass, bandreject and allpass,
  Q for the others, as in sox.
  """
  if text is None:
    return default_q
  text = str(text).strip().lower()
  unit = text[-1] if text[-1] in "qhko" else bare
  value = _num(text[:-1] if text[-1] in "qhko" else text)
  if unit == "q":
    return value
  if unit == "h":
    return freq / value
  if unit == "k":
    return freq / (value * 1000)
  return math.sqrt(2 ** value) / (2 ** value - 1)


# ---------------------------------------------------------------------------
# Effects. Each takes (waveform [channel, time] float32, sample_rate, args) and
# returns (waveform, sample_rate).


def _F():
  import torchaudio.functional as F
  return F


def _gain(x, sr, args):
  normalize = False
  rest = []
  for a in args:
    if a == "-n":
      normalize = True
    elif a in ("-e", "-B", "-b", "-r", "-l", "-h"):
      continue
    else:
      rest.append(a)
  db = _num(rest[0]) if rest else 0.0
  if normalize:
    peak = x.abs().max()
    if peak > 0:
      x = x / peak
  return x * (10 ** (db / 20)), sr


def _vol(x, sr, args):
  if not args:
    raise ValueError("vol needs a gain")
  text = args[0].strip()
  kind = args[1].lower() if len(args) > 1 and args[1].lower() in ("amplitude", "power", "db") else None
  if text.lower().endswith("db"):
    kind, text = "db", text[:-2]
  value = _num(text)
  if kind == "db":
    factor = 10 ** (value / 20)
  elif kind == "power":
    factor = math.sqrt(value)
  else:
    factor = value
  return (x * factor).clamp(-1, 1), sr


def _rate(x, sr, args):
  values = [a for a in args if not a.startswith("-")]
  if not values:
    raise ValueError("rate needs a sample rate")
  new_sr = int(round(_freq(values[-1])))
  if new_sr == sr:
    return x, sr
  return _F().resample(x, sr, new_sr), new_sr


def _speed(x, sr, args):
  factor = _num(args[0][:-1]) if args[0].endswith("c") else _num(args[0])
  if args[0].endswith("c"):
    factor = 2 ** (factor / 1200)
  # As in torchaudio's sox: speed only changes the rate; add "rate" after it.
  return x, sr * factor


def _wsola(x, sr, factor):
  """Change tempo by ``factor`` without changing pitch (WSOLA, as sox's tempo does).

  Uses sox's default timings: 82 ms segments, 14.68 ms search, 12 ms overlap.
  """
  length = x.shape[-1]
  seg = max(8, int(round(sr * 0.082)))
  search = max(1, int(round(sr * 0.01468)))
  overlap = max(4, int(round(sr * 0.012)))
  hop_out = seg - overlap
  hop_in = hop_out * factor
  mono = x.mean(0)
  fade = torch.linspace(0, 1, overlap, dtype=x.dtype, device=x.device)
  pieces = [x[:, :seg]]
  tail = x[:, seg - overlap:seg]
  k = 1
  while True:
    expected = int(round(k * hop_in))
    lo = max(0, expected - search)
    hi = min(length - seg, expected + search)
    if hi < lo:
      break
    region = mono[lo:hi + overlap]
    cands = region.unfold(0, overlap, 1)  # [n, overlap]
    target = tail.mean(0)
    score = (cands * target).sum(-1) / (cands.norm(dim=-1) + 1e-9)
    start = lo + int(torch.argmax(score))
    chunk = x[:, start:start + seg]
    mixed = tail * (1 - fade) + chunk[:, :overlap] * fade
    pieces[-1] = pieces[-1][:, :-overlap]
    pieces.append(mixed)
    pieces.append(chunk[:, overlap:])
    tail = chunk[:, -overlap:]
    k += 1
  y = torch.cat(pieces, -1)
  target_len = int(round(length / factor))
  if y.shape[-1] < target_len:
    y = torch.nn.functional.pad(y, (0, target_len - y.shape[-1]))
  return y[:, :target_len]


def _tempo(x, sr, args):
  values = [a for a in args if not a.startswith("-")]
  factor = _num(values[0])
  if factor == 1:
    return x, sr
  return _wsola(x, sr, factor), sr


def _pitch(x, sr, args):
  values = [a for a in args if not a.startswith("-")]
  cents = _num(values[0])
  if cents == 0:
    return x, sr
  ratio = 2 ** (cents / 1200)
  # As sox does: stretch the duration by ratio, then resample back to the length.
  y = _wsola(x, sr, 1 / ratio)
  y = _F().resample(y, int(round(sr * ratio)), int(sr))
  n = x.shape[-1]
  if y.shape[-1] < n:
    y = torch.nn.functional.pad(y, (0, n - y.shape[-1]))
  return y[:, :n], sr


def _channels(x, sr, args):
  n = int(_num(args[0]))
  c = x.shape[0]
  if n == c:
    return x, sr
  if n == 1:
    return x.mean(0, keepdim=True), sr
  if c == 1:
    return x.repeat(n, 1), sr
  return x.mean(0, keepdim=True).repeat(n, 1), sr


def _remix(x, sr, args):
  outs = [a for a in args if a not in ("-a", "-m", "-p")]
  if outs == ["-"]:
    return x.mean(0, keepdim=True), sr
  result = []
  for spec in outs:
    if spec in ("0",):
      result.append(torch.zeros_like(x[0]))
      continue
    picks, gains = [], []
    for part in spec.split(","):
      m = re.fullmatch(r"(\d*)(?:-(\d*))?(?:[vpi](-?[0-9.]+))?", part)
      if not m:
        raise ValueError(f"Can't read remix channel spec {spec!r}")
      start = int(m.group(1)) if m.group(1) else 1
      if m.group(2) is not None or "-" in part.split("v")[0]:
        end = int(m.group(2)) if m.group(2) else x.shape[0]
      else:
        end = start
      for ch in range(start, end + 1):
        if ch > x.shape[0]:
          raise ValueError(f"remix: channel {ch} does not exist")
        picks.append(ch - 1)
        gains.append(_num(m.group(3)) if m.group(3) else None)
    auto = 1.0 / len(picks)
    mix = sum(x[ch] * (g if g is not None else auto) for ch, g in zip(picks, gains, strict=True))
    result.append(mix)
  return torch.stack(result), sr


def _trim(x, sr, args):
  length = x.shape[-1]
  start = _position(args[0], sr, length)
  end = length
  if len(args) > 1:
    end = _position(args[1], sr, length, last=start)
  start, end = max(0, min(start, length)), max(0, min(end, length))
  return x[..., start:end], sr


def _pad(x, sr, args):
  head = tail = 0
  inserts = []
  for i, a in enumerate(args):
    if "@" in a:
      amount, at = a.split("@", 1)
      inserts.append((_position(at, sr, x.shape[-1]), _time_samples(amount, sr)))
    elif i == 0:
      head = _time_samples(a, sr)
    else:
      tail = _time_samples(a, sr)
  for at, amount in sorted(inserts, reverse=True):
    x = torch.cat([x[..., :at], x.new_zeros(x.shape[0], amount), x[..., at:]], -1)
  return torch.nn.functional.pad(x, (head, tail)), sr


_FADE_SHAPES = {"q": "quarter_sine", "h": "half_sine", "t": "linear", "l": "logarithmic",
                "p": "exponential"}


def _fade(x, sr, args):
  import torchaudio.transforms as T
  args = list(args)
  shape = _FADE_SHAPES.get(args[0]) if args and args[0] in _FADE_SHAPES else None
  if shape:
    args = args[1:]
  shape = shape or "logarithmic"
  length = x.shape[-1]
  fade_in = _time_samples(args[0], sr)
  stop = length
  if len(args) > 1:
    stop = length if args[1] in ("0", "-0") else _position(args[1], sr, length)
  fade_out = fade_in if len(args) <= 2 and len(args) > 1 else 0
  if len(args) > 2:
    fade_out = _time_samples(args[2], sr)
  stop = max(0, min(stop, length))
  x = x[..., :stop]
  return T.Fade(fade_in_len=fade_in, fade_out_len=fade_out, fade_shape=shape)(x), sr


def _one_pole(x, sr, freq, high):
  p = math.exp(-2 * math.pi * freq / sr)
  if high:
    b = [(1 + p) / 2, -(1 + p) / 2]
  else:
    b = [1 - p, 0.0]
  a = [1.0, -p]
  return _F().lfilter(x, torch.tensor(a, dtype=x.dtype), torch.tensor(b, dtype=x.dtype))


def _pass(high):
  def effect(x, sr, args):
    args = list(args)
    poles = 2
    if args and args[0] in ("-1", "-2"):
      poles = int(args.pop(0)[1:])
    freq = _freq(args[0])
    if poles == 1:
      return _one_pole(x, sr, freq, high), sr
    q = _q_from_width(args[1] if len(args) > 1 else None, freq)
    fn = _F().highpass_biquad if high else _F().lowpass_biquad
    return fn(x, sr, freq, Q=q), sr
  return effect


def _bandpass(x, sr, args):
  args = list(args)
  const_skirt = False
  if args and args[0] == "-c":
    const_skirt = True
    args.pop(0)
  freq = _freq(args[0])
  q = _q_from_width(args[1] if len(args) > 1 else None, freq, bare="h")
  return _F().bandpass_biquad(x, sr, freq, Q=q, const_skirt_gain=const_skirt), sr


def _bandreject(x, sr, args):
  freq = _freq(args[0])
  q = _q_from_width(args[1] if len(args) > 1 else None, freq, bare="h")
  return _F().bandreject_biquad(x, sr, freq, Q=q), sr


def _allpass(x, sr, args):
  freq = _freq(args[0])
  q = _q_from_width(args[1] if len(args) > 1 else None, freq, bare="h")
  return _F().allpass_biquad(x, sr, freq, Q=q), sr


def _equalizer(x, sr, args):
  freq = _freq(args[0])
  q = _q_from_width(args[1], freq)
  return _F().equalizer_biquad(x, sr, freq, _num(args[2]), Q=q), sr


def _shelf(fn_name, default_freq):
  def effect(x, sr, args):
    gain = _num(args[0])
    freq = _freq(args[1]) if len(args) > 1 else default_freq
    q = _q_from_width(args[2] if len(args) > 2 else None, freq)
    return getattr(_F(), fn_name)(x, sr, gain, central_freq=freq, Q=q), sr
  return effect


def _dither(x, sr, args):
  shaping = "-s" in args
  return _F().dither(x, density_function="TPDF", noise_shaping=shaping), sr


def _reverse(x, sr, args):
  return x.flip(-1), sr


def _norm(x, sr, args):
  db = _num(args[-1]) if args and args[-1] not in ("-i", "-b") else 0.0
  peak = x.abs().max()
  if peak > 0:
    x = x / peak * (10 ** (db / 20))
  return x, sr


def _dcshift(x, sr, args):
  limiter = _num(args[1]) if len(args) > 1 else None
  return _F().dcshift(x, _num(args[0]), limiter), sr


def _overdrive(x, sr, args):
  gain = _num(args[0]) if args else 20.0
  colour = _num(args[1]) if len(args) > 1 else 20.0
  return _F().overdrive(x, gain, colour), sr


def _contrast(x, sr, args):
  return _F().contrast(x, _num(args[0]) if args else 75.0), sr


def _riaa(x, sr, args):
  return _F().riaa_biquad(x, int(sr)), sr


def _deemph(x, sr, args):
  return _F().deemph_biquad(x, int(sr)), sr


_EFFECTS = {
    "allpass": _allpass, "bandpass": _bandpass, "bandreject": _bandreject,
    "bass": _shelf("bass_biquad", 100.0), "channels": _channels, "contrast": _contrast,
    "dcshift": _dcshift, "deemph": _deemph, "dither": _dither, "equalizer": _equalizer,
    "fade": _fade, "gain": _gain, "highpass": _pass(True), "lowpass": _pass(False),
    "norm": _norm, "overdrive": _overdrive, "pad": _pad, "pitch": _pitch, "rate": _rate,
    "remix": _remix, "reverse": _reverse, "riaa": _riaa, "speed": _speed, "tempo": _tempo,
    "treble": _shelf("treble_biquad", 3000.0), "trim": _trim, "vol": _vol,
}


from . import _sox_more  # noqa: E402

_EFFECTS.update(_sox_more.EFFECTS)


def effect_names() -> List[str]:
  """List the effects this module supports (a subset of libsox's)."""
  return sorted(_EFFECTS)


def _apply(x, sr, effects):
  for effect in effects:
    if not effect:
      continue
    name, args = effect[0], [str(a) for a in effect[1:]]
    fn = _EFFECTS.get(name)
    if fn is None:
      raise NotImplementedError(
          f"torchaudio-compat does not support the sox effect {name!r} yet. "
          f"Supported effects: {', '.join(effect_names())}.")
    x, sr = fn(x, sr, args)
  out_sr = int(round(sr))
  if out_sr != sr:
    # A trailing "speed" with no "rate": resample so the result keeps its duration
    # change but has a whole-number rate.
    x = _F().resample(x, int(round(sr * 1000)), out_sr * 1000)
  return x, out_sr


def apply_effects_tensor(tensor: torch.Tensor, sample_rate: int, effects: List[List[str]],
                         channels_first: bool = True) -> Tuple[torch.Tensor, int]:
  """Apply sox effects to a tensor, as torchaudio 2.8 did.

  Args:
    tensor: Audio as ``[channel, time]`` (or ``[time, channel]`` with
      ``channels_first=False``). Integer tensors are converted to float32.
    sample_rate: Sample rate of ``tensor``.
    effects: Effects with their arguments, such as ``[["gain", "-6"], ["rate", "8000"]]``.
    channels_first: Layout of ``tensor`` and of the result.

  Returns:
    The processed audio (float32) and its sample rate.
  """
  x = tensor if channels_first else tensor.t()
  if not x.is_floating_point():
    x = _int_to_float(x)
  x = x.to(torch.float32)
  y, sr = _apply(x, sample_rate, effects)
  y = y.to(torch.float32)
  return (y if channels_first else y.t()), sr


def _int_to_float(x):
  if x.dtype == torch.uint8:
    return (x.to(torch.float32) - 128) / 128
  info = torch.iinfo(x.dtype)
  return x.to(torch.float32) / -info.min


def apply_effects_file(path, effects: List[List[str]], normalize: bool = True,
                       channels_first: bool = True, format: Optional[str] = None):
  """Load an audio file and apply sox effects to it, as torchaudio 2.8 did.

  Returns:
    The processed audio and its sample rate. With ``normalize=False`` and an
    integer source, the result is converted back to the source's integer dtype.
  """
  from . import _io
  waveform, sr = _io.load(path, normalize=normalize, format=format)
  dtype = waveform.dtype
  y, sr = apply_effects_tensor(waveform, sr, effects)
  if not normalize and not dtype.is_floating_point:
    if dtype == torch.uint8:
      y = (y * 128 + 128).round().clamp(0, 255).to(dtype)
    else:
      info = torch.iinfo(dtype)
      y = (y * -info.min).round().clamp(info.min, info.max).to(dtype)
  return (y if channels_first else y.t()), sr
