# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""More sox effects: reverb, silence, vad, echo, echos, phaser, flanger, tremolo,
repeat, delay, swap, downsample, upsample, band, compand, chorus, earwax,
stretch, sinc and loudness.

reverb and silence follow the algorithms of sox 14.4 (reverb.c, by Rob Sykes,
and silence.c, by Chris Bagwell), re-implemented here from their published
behavior; the filters run block by block in NumPy so long files stay fast.
"""
import math
import re

import numpy as np
import torch


def _num(text):
  try:
    return float(text)
  except ValueError:
    raise ValueError(f"Expected a number, got {text!r}") from None


def _F():
  import torchaudio.functional as F
  return F


# ---------------------------------------------------------------------------
# reverb


_COMB_LENGTHS = (1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617)
_ALLPASS_LENGTHS = (225, 341, 441, 556)
_STEREO_ADJUST = 12


def _comb(x, size, feedback, damping):
  """sox's comb filter: a delay line of ``size`` with a one-pole low-pass in its feedback.

  For each sample: out = line[n - size]; store = out + (store - out) * damping;
  line[n] = in + store * feedback. The low-pass only looks back one sample and the
  line ``size`` samples, so each block of ``size`` samples can be done at once.
  """
  n = x.shape[0]
  w = np.zeros(n + size)  # w[k + size] is the value written at sample k
  store = 0.0
  a = torch.tensor([1.0, -damping], dtype=torch.float64)
  b = torch.tensor([1.0 - damping, 0.0], dtype=torch.float64)
  lfilter = _F().lfilter
  for start in range(0, n, size):
    end = min(start + size, n)
    o = w[start:end]
    decay = damping ** np.arange(1, end - start + 1)
    s = lfilter(torch.from_numpy(o.copy()), a, b, clamp=False).numpy() + store * decay
    store = s[-1]
    w[start + size:end + size] = x[start:end] + s * feedback
  return w[:n]


def _allpass(x, size):
  """sox's allpass: out = delayed - in, with delayed fed back at half gain."""
  n = x.shape[0]
  v = np.zeros(n + size)
  y = np.empty(n)
  for start in range(0, n, size):
    end = min(start + size, n)
    delayed = v[start:end]
    v[start + size:end + size] = x[start:end] + delayed * 0.5
    y[start:end] = delayed - x[start:end]
  return y


def _filter_array(x, rate, scale, offset, feedback, damping, gain):
  # As in sox, the stereo offset flips sign from one filter to the next.
  r = rate / 44100.0
  out = np.zeros_like(x)
  for length in _COMB_LENGTHS:
    size = int(scale * r * (length + _STEREO_ADJUST * offset) + 0.5)
    out += _comb(x, max(size, 1), feedback, damping)
    offset = -offset
  for length in _ALLPASS_LENGTHS:
    size = int(r * (length + _STEREO_ADJUST * offset) + 0.5)
    out = _allpass(out, max(size, 1))
    offset = -offset
  return out * gain


def _reverb(x, sr, args):
  args = list(args)
  wet_only = "-w" in args or "--wet-only" in args
  args = [a for a in args if a not in ("-w", "--wet-only")]
  defaults = [50.0, 50.0, 100.0, 100.0, 0.0, 0.0]
  values = [_num(a) for a in args[:6]] + defaults[len(args[:6]):]
  reverberance, hf_damping, room_scale, stereo_depth, pre_delay_ms, wet_gain_db = values
  channels = x.shape[0]
  if channels > 2:
    stereo_depth = 0.0
  scale = room_scale / 100 * 0.9 + 0.1
  depth = stereo_depth / 100
  a = -1 / math.log(1 - 0.3)
  b = 100 / (math.log(1 - 0.98) * a + 1)
  feedback = 1 - math.exp((reverberance - b) / (a * b))
  damping = hf_damping / 100 * 0.3 + 0.2
  gain = 10 ** (wet_gain_db / 20) * 0.015
  delay = int(pre_delay_ms / 1000 * sr + 0.5)
  data = x.detach().cpu().to(torch.float64).numpy()

  def wet(sig, n_out):
    delayed = np.concatenate([np.zeros(delay), sig])[:sig.shape[0]]
    return [_filter_array(delayed, sr, scale, i * depth, feedback, damping, gain)
            for i in range(n_out)]

  dry = 0.0 if wet_only else 1.0
  if channels == 1 and stereo_depth:
    w = wet(data[0], 2)
    out = np.stack([dry * data[0] + w[0], dry * data[0] + w[1]])
  elif channels == 2 and stereo_depth:
    w0, w1 = wet(data[0], 2), wet(data[1], 2)
    out = np.stack([dry * data[0] + 0.5 * (w0[0] + w1[0]),
                    dry * data[1] + 0.5 * (w0[1] + w1[1])])
  else:
    out = np.stack([dry * data[c] + wet(data[c], 1)[0] for c in range(channels)])
  return torch.from_numpy(np.clip(out, -1.0, 1.0)).to(x.dtype), sr


# ---------------------------------------------------------------------------
# silence


def _threshold(text):
  text = str(text).strip()
  if text.endswith("%"):
    return _num(text[:-1]), "%"
  if text.endswith("d"):
    return _num(text[:-1]), "d"
  return _num(text), "%"


def _above(rms, value, unit):
  ratio = rms  # rms of float samples is already relative to full scale
  if unit == "%":
    return ratio * 100.0 > value
  with np.errstate(divide="ignore"):
    return 20 * np.log10(np.maximum(ratio, 1e-300)) > value


def _rms(data, start, window):
  """Per frame and channel, the rms sox's silence effect compares with the threshold.

  The window holds the last ``window`` interleaved samples since ``start`` (sox
  clears it when silence restarts). For each channel of a frame, sox swaps the
  oldest sample for that channel's new one before any of the frame is added.
  """
  frames, channels = data.shape
  s = data[start:].reshape(-1)
  sq = np.concatenate([np.zeros(1), np.cumsum(s * s)])
  idx = np.arange(0, s.shape[0], channels)
  lo = np.maximum(idx - window, 0)
  before = sq[idx] - sq[lo]
  oldest_idx = idx - window
  oldest = np.where(oldest_idx >= 0, s[np.maximum(oldest_idx, 0)] ** 2, 0.0)
  rms = np.sqrt(np.maximum(before[:, None] - oldest[:, None] + data[start:] ** 2, 0) / window)
  return rms


def _silence(x, sr, args):
  from .sox_effects import _time_samples
  args = list(args)
  leave = False
  if args and args[0] == "-l":
    leave = True
    args.pop(0)
  if not args:
    raise ValueError("silence needs above-periods")
  start_periods = int(_num(args[0]))
  pos = 1
  start_dur, start_thr = 0, (0.0, "%")
  if start_periods > 0:
    start_dur = _time_samples(args[1], sr)
    start_thr = _threshold(args[2])
    pos = 3
  stop_periods, restart, stop_dur, stop_thr = 0, False, 0, (0.0, "%")
  if len(args) > pos:
    stop_periods = int(_num(args[pos]))
    if stop_periods < 0:
      stop_periods, restart = -stop_periods, True
    stop_dur = _time_samples(args[pos + 1], sr)
    stop_thr = _threshold(args[pos + 2])
  data = x.detach().cpu().to(torch.float64).numpy().T  # [frames, channels]
  frames, channels = data.shape
  window = max(int(sr / 50) * channels, 1)

  rms = _rms(data, 0, window)
  base = 0

  def above(i, thr):
    return bool(np.any(_above(rms[i - base], thr[0], thr[1])))

  keep = []  # (start, end) frame ranges to output, in order
  mode = "trim" if start_periods > 0 else "copy"
  found = 0
  run_start = None
  run_len = 0
  hold_start, hold_len = None, 0
  stop_found = 0
  i = 0
  while i < frames:
    if mode == "trim":
      if above(i, start_thr):
        if run_len == 0:
          run_start = i
        run_len += 1
        if run_len >= max(start_dur, 1):
          found += 1
          if found >= start_periods:
            keep.append((run_start, i + 1))
            mode, run_len = "copy", 0
            hold_start, hold_len = None, 0
          else:
            run_len = 0
      else:
        run_len = 0
      i += 1
      continue
    if mode == "stop":
      break
    # copy
    if not stop_periods:
      keep.append((i, frames))
      break
    if above(i, stop_thr):
      if hold_len and not leave:
        keep.append((hold_start, hold_start + hold_len))
        hold_start, hold_len = None, 0
      keep.append((i, i + 1))
      i += 1
      continue
    if hold_len == 0:
      hold_start = i
    hold_len += 1
    if leave:
      keep.append((i, i + 1))
    i += 1
    if hold_len >= stop_dur:
      stop_found += 1
      if stop_found >= stop_periods:
        hold_start, hold_len = None, 0
        if not restart:
          mode = "stop"
          break
        stop_found, found, run_len = 0, 0, 0
        mode = "trim" if start_periods > 0 else "trim0"
        rms = _rms(data, i, window)
        base = i
        if mode == "trim0":
          # No start periods: resume at the first frame above the start threshold.
          while i < frames and not above(i, start_thr):
            i += 1
          mode = "copy"
      else:
        if not leave:
          keep.append((hold_start, hold_start + hold_len))
        hold_start, hold_len = None, 0
  if mode == "copy" and hold_len and not leave:
    keep.append((hold_start, hold_start + hold_len))
  if not keep:
    return x[:, :0], sr
  idx = np.concatenate([np.arange(a, b) for a, b in _merge(keep)])
  return x[:, torch.from_numpy(idx)], sr


def _merge(ranges):
  out = []
  for a, b in ranges:
    if out and out[-1][1] == a:
      out[-1] = (out[-1][0], b)
    else:
      out.append((a, b))
  return out


# ---------------------------------------------------------------------------
# vad, echo, echos, phaser, flanger, tremolo, and simple ones


_VAD_OPTS = {"-t": "trigger_level", "-T": "trigger_time", "-s": "search_time",
             "-g": "allowed_gap", "-p": "pre_trigger_time", "-b": "boot_time",
             "-N": "noise_up_time", "-n": "noise_down_time", "-r": "noise_reduction_amount",
             "-f": "measure_freq", "-m": "measure_duration", "-M": "measure_smooth_time",
             "-h": "hp_filter_freq", "-l": "lp_filter_freq", "-H": "hp_lifter_freq",
             "-L": "lp_lifter_freq"}


def _vad(x, sr, args):
  kwargs = {}
  args = list(args)
  while args:
    opt = args.pop(0)
    if opt not in _VAD_OPTS or not args:
      raise ValueError(f"vad: unknown option {opt!r}")
    kwargs[_VAD_OPTS[opt]] = _num(args.pop(0))
  return _F().vad(x, int(sr), **kwargs), sr


def _delays(args, sr):
  if len(args) < 4 or len(args) % 2:
    raise ValueError("echo needs gain-in gain-out and pairs of delay (ms) and decay")
  gain_in, gain_out = _num(args[0]), _num(args[1])
  pairs = [(int(_num(args[i]) * sr / 1000.0), _num(args[i + 1])) for i in range(2, len(args), 2)]
  return gain_in, gain_out, pairs


def _echo(x, sr, args):
  gain_in, gain_out, pairs = _delays(args, sr)
  tail = max(d for d, _ in pairs)
  xp = torch.nn.functional.pad(x.to(torch.float64), (0, tail))
  y = xp * gain_in
  for d, decay in pairs:
    y = y + torch.nn.functional.pad(xp, (d, 0))[..., :xp.shape[-1]] * decay
  return (y * gain_out).clamp(-1, 1).to(x.dtype), sr


def _echos(x, sr, args):
  # As in sox: each delay line is fed the line before it as just written, which
  # makes line j carry (j + 1) times the input, delayed by its own delay only.
  gain_in, gain_out, pairs = _delays(args, sr)
  tail = sum(d for d, _ in pairs)
  xp = torch.nn.functional.pad(x.to(torch.float64), (0, tail))
  n = xp.shape[-1]
  y = xp * gain_in
  for j, (d, decay) in enumerate(pairs):
    y = y + torch.nn.functional.pad(xp * (j + 1), (d, 0))[..., :n] * decay
  return (y * gain_out).clamp(-1, 1).to(x.dtype), sr


def _phaser(x, sr, args):
  args = list(args)
  sinusoidal = True
  if args and args[-1] in ("-s", "-t"):
    sinusoidal = args.pop() == "-s"
  values = [_num(a) for a in args]
  defaults = [0.4, 0.74, 3.0, 0.4, 0.5]
  values += defaults[len(values):]
  return _F().phaser(x, int(sr), *values[:5], sinusoidal=sinusoidal), sr


def _flanger(x, sr, args):
  args = list(args)
  keys = ["delay", "depth", "regen", "width", "speed", "modulation", "phase", "interpolation"]
  kwargs = {}
  for key, value in zip(keys, args, strict=False):
    if key == "modulation":
      kwargs[key] = {"sine": "sinusoidal", "sin": "sinusoidal", "triangle": "triangular",
                     "tri": "triangular"}.get(value, value)
    elif key == "interpolation":
      kwargs[key] = {"lin": "linear", "quad": "quadratic"}.get(value, value)
    else:
      kwargs[key] = _num(value)
  return _F().flanger(x, int(sr), **kwargs), sr


def _tremolo(x, sr, args):
  speed = _num(args[0])
  depth = _num(args[1]) if len(args) > 1 else 40.0
  t = torch.arange(x.shape[-1], dtype=torch.float64) / sr
  gain = 1 - (depth / 200) * (1 - torch.cos(2 * math.pi * speed * t))
  return (x.to(torch.float64) * gain).to(x.dtype), sr


def _repeat(x, sr, args):
  count = int(_num(args[0])) if args else 1
  return x.repeat(1, count + 1), sr


def _delay(x, sr, args):
  from .sox_effects import _time_samples
  delays = [_time_samples(a, sr) for a in args]
  channels = x.shape[0]
  delays = (delays + [delays[-1] if delays else 0] * channels)[:channels] if delays else [0] * channels
  delays = [delays[c] if c < len(args) else 0 for c in range(channels)]
  longest = max(delays)
  out = x.new_zeros(channels, x.shape[-1] + longest)
  for c, d in enumerate(delays):
    out[c, d:d + x.shape[-1]] = x[c]
  return out, sr


def _swap(x, sr, args):
  if x.shape[0] < 2:
    return x, sr
  order = list(range(x.shape[0]))
  for c in range(0, x.shape[0] - 1, 2):
    order[c], order[c + 1] = order[c + 1], order[c]
  return x[order], sr


def _downsample(x, sr, args):
  factor = int(_num(args[0])) if args else 2
  return x[..., ::factor], sr / factor


def _upsample(x, sr, args):
  factor = int(_num(args[0])) if args else 2
  out = x.new_zeros(x.shape[0], x.shape[-1] * factor)
  out[..., ::factor] = x
  return out, sr * factor


def _band(x, sr, args):
  from .sox_effects import _freq, _q_from_width
  args = list(args)
  noise = False
  if args and args[0] == "-n":
    noise = True
    args.pop(0)
  freq = _freq(args[0])
  q = _q_from_width(args[1] if len(args) > 1 else None, freq, bare="h")
  return _F().band_biquad(x, int(sr), freq, Q=q, noise=noise), sr


EFFECTS = {
    "reverb": _reverb, "silence": _silence, "vad": _vad, "echo": _echo, "echos": _echos,
    "phaser": _phaser, "flanger": _flanger, "tremolo": _tremolo, "repeat": _repeat,
    "delay": _delay, "swap": _swap, "downsample": _downsample, "upsample": _upsample,
    "band": _band,
}


# ---------------------------------------------------------------------------
# compand (sox compand.c and compandt.c; FFmpeg's compand filter is a port)


def _db_value(text):
  text = str(text).strip().lower()
  if text in ("-inf", "-infinity"):
    return -20 * math.log10(2 ** 31)  # sox's -inf: one step above zero
  return _num(text)


def _transfer(points, gain_db):
  """Build sox's soft-knee transfer function. Returns an evaluator of gain(level)."""
  curve_db = 0.01
  if ":" in points:
    knee, points = points.split(":", 1)
    curve_db = max(_num(knee), 0.01)
  values = [_db_value(v) for v in points.split(",") if v.strip()]
  commas = points.count(",")
  pts = []
  i = 0
  while i < len(values):
    x = values[i]
    if pts or (commas & 1):
      y = values[i + 1]
      i += 2
    else:
      y = x
      i += 1
    if pts and pts[-1][0] > x:
      raise ValueError("compand: transfer function input values must be strictly increasing")
    pts.append([x, y - x])
  nb_points = len(pts)
  n_seg = (nb_points + 4) * 2
  seg = [[0.0, 0.0, 0.0, 0.0] for _ in range(n_seg)]  # x, y, a, b

  def S(k):
    return seg[2 * k]

  for k, (x, y) in enumerate(pts):
    seg[2 * (k + 1)][0], seg[2 * (k + 1)][1] = x, y
  num = nb_points
  if num == 0 or seg[2 * num][0]:
    num += 1
  S(0)[0] = S(1)[0] - 2 * curve_db
  S(0)[1] = S(1)[1]
  num += 1
  k = 2
  while k < num:
    g1 = (S(k - 1)[1] - S(k - 2)[1]) * (S(k)[0] - S(k - 1)[0])
    g2 = (S(k)[1] - S(k - 1)[1]) * (S(k - 1)[0] - S(k - 2)[0])
    if abs(g1 - g2):
      k += 1
      continue
    num -= 1
    k -= 1
    for j in range(k, num):
      seg[2 * j][:] = seg[2 * (j + 1)][:]
    k += 1
  for j in range(0, n_seg, 2):
    seg[j][1] += gain_db
    seg[j][0] *= math.log(10) / 20
    seg[j][1] *= math.log(10) / 20
  radius = curve_db * math.log(10) / 20
  with np.errstate(all="ignore"):
    i = 4
    while i < n_seg:
      def L(d, i=i):  # noqa: N802 - named like FFmpeg's L() macro
        return seg[i - d]
      L(4)[2] = 0.0
      L(4)[3] = _div(L(2)[1] - L(4)[1], L(2)[0] - L(4)[0])
      L(2)[2] = 0.0
      L(2)[3] = _div(L(0)[1] - L(2)[1], L(0)[0] - L(2)[0])
      theta = math.atan2(L(2)[1] - L(4)[1], L(2)[0] - L(4)[0])
      length = math.hypot(L(2)[0] - L(4)[0], L(2)[1] - L(4)[1])
      r = min(radius, length)
      L(3)[0] = L(2)[0] - r * math.cos(theta)
      L(3)[1] = L(2)[1] - r * math.sin(theta)
      theta = math.atan2(L(0)[1] - L(2)[1], L(0)[0] - L(2)[0])
      length = math.hypot(L(0)[0] - L(2)[0], L(0)[1] - L(2)[1])
      r = min(radius, length / 2)
      x = L(2)[0] + r * math.cos(theta)
      y = L(2)[1] + r * math.sin(theta)
      cx = (L(3)[0] + L(2)[0] + x) / 3
      cy = (L(3)[1] + L(2)[1] + y) / 3
      L(2)[0], L(2)[1] = x, y
      in1, out1 = cx - L(3)[0], cy - L(3)[1]
      in2, out2 = L(2)[0] - L(3)[0], L(2)[1] - L(3)[1]
      L(3)[2] = _div(_div(out2, in2) - _div(out1, in1), in2 - in1)
      L(3)[3] = _div(out1, in1) - L(3)[2] * in1
      i += 2
    seg[i - 3][0] = 0.0
    seg[i - 3][1] = seg[i - 2][1]
  in_min = math.exp(seg[1][0])
  out_min = math.exp(seg[1][1])
  xs = [s[0] for s in seg]

  def gain(level):
    if level < in_min:
      return out_min
    lg = math.log(level)
    j = 1
    while j < n_seg and lg > xs[j]:
      j += 1
    s = seg[j - 1]
    d = lg - s[0]
    return math.exp(s[1] + d * (s[2] * d + s[3]))

  return gain


def _div(a, b):
  if b == 0:
    return math.copysign(math.inf, a) if a else math.nan
  return a / b


def _compand(x, sr, args):
  if len(args) < 2:
    raise ValueError("compand needs attack,decay and a transfer function")
  times = [_num(v) for v in args[0].split(",")]
  if len(times) % 2:
    raise ValueError("compand: attack and decay times come in pairs")
  gain_db = _num(args[2]) if len(args) > 2 else 0.0
  init = 10 ** (_num(args[3]) / 20) if len(args) > 3 else 1.0
  delay = int(_num(args[4]) * sr) if len(args) > 4 else 0
  transfer = _transfer(args[1], gain_db)

  def coef(t):
    return 1.0 if t == 0 else 1.0 - math.exp(-1.0 / (sr * t))

  pairs = [(coef(times[i]), coef(times[i + 1])) for i in range(0, len(times), 2)]
  data = x.detach().cpu().to(torch.float64).numpy()
  channels, n = data.shape
  linked = len(pairs) == 1 and channels > 1
  if not linked and len(pairs) < channels:
    pairs += [pairs[-1]] * (channels - len(pairs))
  vols = [init] * (1 if linked else channels)
  out = np.empty_like(data)
  levels = np.abs(data).max(0) if linked else None
  gains = np.empty((len(vols), n))
  for c in range(len(vols)):
    attack, decay = pairs[c]
    v = vols[c]
    src = levels if linked else np.abs(data[c])
    g = gains[c]
    for i in range(n):
      delta = src[i] - v
      v += delta * (attack if delta > 0 else decay)
      g[i] = transfer(v)
  for c in range(channels):
    g = gains[0 if linked else c]
    if delay:
      # Look-ahead: sample i is scaled by the gain reached at i + delay.
      shifted = np.concatenate([g[delay:], np.full(min(delay, n), g[-1])])[:n]
      out[c] = data[c] * shifted
    else:
      out[c] = data[c] * g
  return torch.from_numpy(np.clip(out, -1.0, 1.0)).to(x.dtype), sr


EFFECTS["compand"] = _compand


# ---------------------------------------------------------------------------
# chorus (sox chorus.c)


def _wave_table(kind, size, lo, hi, phase):
  """sox's lsx_generate_wave_table for integer tables."""
  offset = int(phase / math.pi / 2 * size + 0.5)
  point = (np.arange(size) + offset) % size
  if kind == "sine":
    d = (np.sin(point / size * 2 * math.pi) + 1) / 2
  else:
    d = point * 2 / size
    quarter = (4 * point) // size
    d = np.where(quarter == 0, d + 0.5, np.where(quarter == 3, d - 1.5, 1.5 - d))
  d = d * (hi - lo) + lo
  d = np.where(d < 0, d - 0.5, d + 0.5)
  return np.trunc(d).astype(np.int64)


def _chorus(x, sr, args):
  args = list(args)
  if len(args) < 7 or (len(args) - 2) % 5:
    raise ValueError("chorus needs gain-in gain-out and groups of delay decay speed depth -s|-t")
  gain_in, gain_out = _num(args[0]), _num(args[1])
  voices = []
  for i in range(2, len(args), 5):
    delay, decay, speed, depth = (_num(v) for v in args[i:i + 4])
    kind = "sine" if args[i + 4] == "-s" else "triangle"
    samples = int((delay + depth) * sr / 1000.0)
    depth_samples = int(depth * sr / 1000.0)
    length = int(sr / speed)
    # Delay tables as torchaudio 2.8's sox built them (measured): the triangle
    # sweeps samples-1-2*depth .. samples-1 starting at its low end; the sine
    # sweeps samples .. samples+depth, which the delay line wraps around to a
    # delay of 0 .. depth samples (a quirk of sox's chorus).
    if kind == "sine":
      table = _wave_table("sine", length, samples, samples + depth_samples, 0.0)
    else:
      table = _wave_table("triangle", length, samples - 1 - 2 * depth_samples, samples - 1,
                          3 * math.pi / 2)
    voices.append((decay, table, samples))
  tail = max(v[2] for v in voices)
  data = x.detach().cpu().to(torch.float64).numpy()
  n = data.shape[1] + tail
  xp = np.concatenate([data, np.zeros((data.shape[0], tail))], axis=1)
  idx = np.arange(n)
  y = xp * gain_in
  for decay, table, _ in voices:
    lag = table[idx % table.shape[0]] % tail
    lag = np.where(lag == 0, tail, lag)
    src = idx - lag
    valid = src >= 0
    delayed = np.where(valid, xp[:, np.maximum(src, 0)], 0.0)
    y = y + delayed * decay
  y = np.clip(y * gain_out, -1.0, 1.0)
  return torch.from_numpy(y).to(x.dtype), sr


EFFECTS["chorus"] = _chorus


# ---------------------------------------------------------------------------
# earwax (sox earwax.c): a 64-tap FIR over interleaved 44.1 kHz stereo


_EARWAX_TAPS = np.array([
    4, -6, 4, -11, -1, -5, 3, 3, -2, 5, -5, 0, 9, 1, 6, 3, -4, -1, -5, -3, -2, -5, -7, 1, 6, -7,
    30, -29, 12, -3, -11, 4, -3, 7, -20, 23, 2, 0, 1, -6, -14, -5, 15, -18, 6, 7, 15, -10,
    -14, 22, -7, -2, -4, 9, 6, -12, 6, -6, 0, -11, 0, -5, 4, 0], dtype=np.float64)


def _earwax(x, sr, args):
  if x.shape[0] != 2 or int(sr) != 44100:
    raise ValueError("earwax only works on 44.1kHz stereo audio")
  data = x.detach().cpu().to(torch.float64).numpy()
  s = data.T.reshape(-1)  # interleaved L, R, L, R ...
  # sox divides each 32-bit sample by 64 before the taps (integers, truncating).
  scaled = np.trunc(s * 2 ** 31 / 64) / 2 ** 31
  y = np.convolve(scaled, _EARWAX_TAPS)[:s.shape[0]]
  out = np.clip(y, -1.0, 1.0).reshape(-1, 2).T
  return torch.from_numpy(np.ascontiguousarray(out)).to(x.dtype), sr


# ---------------------------------------------------------------------------
# stretch (sox stretch.c): overlap-add with linear fades


def _stretch_channel(sig, sr, factor, window_ms, shift, fading):
  size = int(sr * 0.001 * window_ms)
  if factor < 1.0:
    ishift = int(shift * size)
    oshift = int(factor * ishift)
  else:
    oshift = int(shift * size)
    ishift = int(oshift / factor)
  fsize = int(fading * size)
  fbuf = np.zeros(max(fsize, 0))
  if fsize > 1:
    slope = 1.0 / (fsize - 1)
    fbuf[0] = 1.0
    fbuf[1:fsize - 1] = slope * (fsize - np.arange(1, fsize - 1) - 1)
    fbuf[fsize - 1] = 0.0
  elif fsize == 1:
    fbuf[0] = 1.0
  weights = np.ones(size)
  if fsize:
    weights[:fsize] = fbuf[::-1]
    weights[size - fsize:] = fbuf
  ibuf = np.zeros(size)
  obuf = np.zeros(size)
  index = size // 2  # start mid-window, as sox does, so the start is not faded
  oindex = index  # and skip the half window of silence that this adds
  out = []
  pos = 0
  n = sig.shape[0]
  while True:
    take = min(n - pos, size - index)
    ibuf[index:index + take] = sig[pos:pos + take]
    pos += take
    index += take
    if index < size:
      break  # input ran out mid-window: drain
    obuf += weights * ibuf
    ibuf[:size - ishift] = ibuf[ishift:].copy()
    index -= ishift
    out.append(obuf[oindex:oshift].copy())
    oindex = max(oindex - oshift, 0)
    obuf[:size - oshift] = obuf[oshift:].copy()
    obuf[size - oshift:] = 0.0
  ibuf[index:] = 0.0
  obuf += weights * ibuf
  out.append(obuf[oindex:index].copy())
  return np.concatenate(out) if out else np.zeros(0)


def _stretch(x, sr, args):
  factor = _num(args[0])
  window = _num(args[1]) if len(args) > 1 else 20.0
  # args[2] is the fade shape; sox only has "lin".
  shift = _num(args[3]) if len(args) > 3 else (1.0 if factor <= 1.0 else 0.8)
  # By default the fade covers the part of each output window that overlaps the
  # next one, at most half the window.
  overlap = 1.0 - (factor * shift if factor < 1.0 else shift)
  fading = _num(args[4]) if len(args) > 4 else min(overlap, 0.5)
  fading = max(fading, 0.0)
  data = x.detach().cpu().to(torch.float64).numpy()
  chans = [_stretch_channel(c, sr, factor, window, shift, fading) for c in data]
  out = np.clip(np.stack(chans), -1.0, 1.0)
  return torch.from_numpy(out).to(x.dtype), sr


EFFECTS["earwax"] = _earwax
EFFECTS["stretch"] = _stretch


# ---------------------------------------------------------------------------
# sinc (sox sinc.c): Kaiser-windowed sinc low-pass, high-pass, band-pass and
# band-reject FIR filters, linear phase.
#
# The Kaiser beta table below gives sox's beta for a stop-band attenuation of 60 dB
# or more, one cubic in the attenuation per octave of transition width. Rows 0 to 2
# are sox's published coefficients; the rest were measured from torchaudio 2.8's
# libsox output, to which they agree within the 32-bit sample precision.

_KAISER_ROWS = (
    (-6.784957e-10, 1.02856e-05, 0.1087556, -0.8978356804),
    (-6.897885e-10, 1.027433e-05, 0.10876, -0.8974658847),
    (-1.000683e-09, 1.030092e-05, 0.1087677, -0.89778056),
    (-3.654474e-10, 1.040631e-05, 0.1087085, -0.891776933),
    (8.106988e-09, 6.983091e-06, 0.1091387, -0.9022060242),
    (9.519571e-09, 7.272678e-06, 0.1090068, -0.8890756924),
    (-5.636521206e-09, 1.342568601e-05, 0.108399466, -0.8565308378),
    (-9.965634719e-08, 5.073528108e-05, 0.1040966579, -0.6822738528),
    (1.604782812e-07, -5.856366133e-05, 0.1185997096, -1.248240395),
    (-1.512188271e-07, 6.363853133e-05, 0.1064617063, -0.8076298027),
)


def _kaiser_beta(att, tr_bw):
  if att >= 60:
    realm = math.log(tr_bw / 0.0005) / math.log(2.0)
    last = len(_KAISER_ROWS) - 1
    c0 = _KAISER_ROWS[min(max(int(realm), 0), last)]
    c1 = _KAISER_ROWS[min(max(int(realm) + 1, 0), last)]
    b0 = ((c0[0] * att + c0[1]) * att + c0[2]) * att + c0[3]
    b1 = ((c1[0] * att + c1[1]) * att + c1[2]) * att + c1[3]
    return b0 + (b1 - b0) * (realm - int(realm))
  if att > 50:
    return 0.1102 * (att - 8.7)
  if att > 20.96:
    return 0.58417 * (att - 20.96) ** 0.4 + 0.07886 * (att - 20.96)
  return 0.0


def _make_lpf(num_taps, fc, beta):
  """Kaiser-windowed sinc; ``fc`` is the cut-off as a fraction of the Nyquist rate."""
  m = num_taps - 1
  z = np.arange(num_taps) - 0.5 * m
  x = z * math.pi
  safe = np.where(x == 0, 1.0, x)
  h = np.where(x == 0, fc, np.sin(fc * x) / safe)
  y = z / (0.5 * m) if m else np.zeros(1)
  return h * np.i0(beta * np.sqrt(np.maximum(1.0 - y * y, 0.0))) / np.i0(beta)


def _sinc_lpf(nyquist, fc, tbw, num_taps, att, beta):
  fc /= nyquist
  if fc <= 0 or fc >= 1:
    return None, beta
  tr_bw = (tbw / nyquist if tbw else 0.05) * 0.5
  if beta < 0:
    beta = _kaiser_beta(att, tr_bw * 0.5 / fc)
  if not num_taps:
    if att < 60:
      a = (att - 7.95) / (2.285 * math.pi * 2)
    else:
      a = ((0.0007528358 - 1.577737e-05 * beta) * beta + 0.6248022) * beta + 0.06186902
    num_taps = min(max(int(math.ceil(a / tr_bw + 1)), 11), 32767)
  return _make_lpf(int(num_taps) | 1, fc, beta), beta


def _invert(h):
  h = -h
  h[h.shape[0] // 2] += 1.0
  return h


def _fir_same(data, h):
  """Filter each row of ``data`` with the linear-phase FIR ``h``; output keeps the length."""
  n = data.shape[-1]
  k = h.shape[0] // 2
  size = 1 << int(math.ceil(math.log2(max(n + h.shape[0] - 1, 1))))
  spec = np.fft.rfft(data, size, axis=-1) * np.fft.rfft(h, size)
  return np.fft.irfft(spec, size, axis=-1)[..., k:k + n]


def _sinc_options(args, i, state, which):
  while i < len(args):
    opt = str(args[i])
    if opt in ("-M", "-I", "-L"):
      state["phase"] = {"-M": 0, "-I": 25, "-L": 50}[opt]
      i += 1
    elif opt in ("-a", "-b", "-p", "-n", "-t") and i + 1 < len(args):
      value = args[i + 1]
      if opt == "-a":
        state["att"] = _num(value)
      elif opt == "-b":
        state["beta"] = _num(value)
      elif opt == "-p":
        state["phase"] = _num(value)
      elif opt == "-n":
        state["taps" + which] = int(_num(value))
      else:
        state["tbw" + which] = _freq_value(value)
      i += 2
    else:
      break
  return i


def _freq_value(text):
  text = str(text).strip().lower()
  if text.endswith("k"):
    return _num(text[:-1]) * 1000
  return _num(text)


def _sinc(x, sr, args):
  args = [str(a) for a in args]
  state = {"att": 120.0, "beta": -1.0, "phase": 50.0, "tbw1": 0.0, "taps1": 0}
  i = _sinc_options(args, 0, state, "1")
  state["tbw0"], state["taps0"] = state["tbw1"], state["taps1"]
  if i >= len(args):
    raise ValueError("sinc needs a frequency, like 3k, -3k or 300-3k")
  spec = args[i]
  i += 1
  if spec.startswith("-"):
    fc0, fc1 = 0.0, _freq_value(spec[1:])
  elif "-" in spec:
    lo, hi = spec.split("-", 1)
    fc0, fc1 = _freq_value(lo), _freq_value(hi)
  else:
    fc0, fc1 = _freq_value(spec), 0.0
  i = _sinc_options(args, i, state, "1")
  if i != len(args):
    raise ValueError(f"sinc does not understand {args[i:]}")
  if state["phase"] != 50:
    raise NotImplementedError(
        "sinc's minimum and intermediate phase options (-M, -I, -p) are not "
        "supported by torchaudio-compat; only the default linear phase is")
  nyquist = sr * 0.5
  if fc0 >= nyquist or fc1 >= nyquist:
    raise ValueError("sinc filter frequency must be less than sample-rate / 2")
  att = state["att"] if state["att"] else 120.0
  h0, beta = _sinc_lpf(nyquist, fc0, state["tbw0"], state["taps0"], att, state["beta"])
  h1, beta = _sinc_lpf(nyquist, fc1, state["tbw1"], state["taps1"], att, beta)
  if h0 is not None:
    h0 = _invert(h0)
  if h0 is None and h1 is None:
    return x, sr
  if h0 is None or h1 is None:
    h = h0 if h1 is None else h1
  else:
    longer, shorter = (h1, h0) if h1.shape[0] > h0.shape[0] else (h0, h1)
    h = longer.copy()
    off = (h.shape[0] - shorter.shape[0]) // 2
    h[off:off + shorter.shape[0]] += shorter
    if fc0 < fc1:
      h = _invert(h)  # sox's band-pass, as sox builds it
  data = x.detach().cpu().to(torch.float64).numpy()
  out = np.clip(_fir_same(data, h), -1.0, 1.0)
  return torch.from_numpy(np.ascontiguousarray(out)).to(x.dtype), sr


EFFECTS["sinc"] = _sinc


# ---------------------------------------------------------------------------
# loudness (sox loudness.c): a linear-phase FIR that changes the gain by the
# difference between two ISO 226 equal-loudness contours.

_ISO226 = (  # frequency, alpha_f, L_U, T_f
    (20, 0.532, -31.6, 78.5), (25, 0.506, -27.2, 68.7), (31.5, 0.480, -23.0, 59.5),
    (40, 0.455, -19.1, 51.1), (50, 0.432, -15.9, 44.0), (63, 0.409, -13.0, 37.5),
    (80, 0.387, -10.3, 31.5), (100, 0.367, -8.1, 26.5), (125, 0.349, -6.2, 22.1),
    (160, 0.330, -4.5, 17.9), (200, 0.315, -3.1, 14.4), (250, 0.301, -2.0, 11.4),
    (315, 0.288, -1.1, 8.6), (400, 0.276, -0.4, 6.2), (500, 0.267, 0.0, 4.4),
    (630, 0.259, 0.3, 3.0), (800, 0.253, 0.5, 2.2), (1000, 0.250, 0.0, 2.4),
    (1250, 0.246, -2.7, 3.5), (1600, 0.244, -4.1, 1.7), (2000, 0.243, -1.0, -1.3),
    (2500, 0.243, 1.7, -4.2), (3150, 0.243, 2.5, -6.0), (4000, 0.242, 1.2, -5.4),
    (5000, 0.242, -2.1, -1.5), (6300, 0.245, -7.1, 6.0), (8000, 0.254, -11.2, 12.6),
    (10000, 0.271, -10.7, 13.9), (12500, 0.301, -3.1, 12.3),
)


def _iso226_spl(phon, af, lu, tf):
  a = 4.47e-3 * (10 ** (0.025 * phon) - 1.15) + (0.4 * 10 ** ((tf + lu) / 10 - 9)) ** af
  return 10 / af * math.log10(a) - lu + 94


def _natural_spline(xs, ys):
  """Second derivatives of the natural cubic spline through (xs, ys), as sox computes them."""
  n = len(xs)
  y2 = [0.0] * n
  u = [0.0] * n
  for i in range(1, n - 1):
    sig = (xs[i] - xs[i - 1]) / (xs[i + 1] - xs[i - 1])
    p = sig * y2[i - 1] + 2
    y2[i] = (sig - 1) / p
    d = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) - (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1])
    u[i] = (6 * d / (xs[i + 1] - xs[i - 1]) - sig * u[i - 1]) / p
  y2[n - 1] = 0.0
  for i in range(n - 2, -1, -1):
    y2[i] = y2[i] * y2[i + 1] + u[i]
  return np.array(y2)


def _spline_eval(xs, ys, y2, x):
  xs = np.asarray(xs)
  ys = np.asarray(ys)
  hi = np.clip(np.searchsorted(xs, x, side="right"), 1, len(xs) - 1)
  lo = hi - 1
  d = xs[hi] - xs[lo]
  a = (xs[hi] - x) / d
  b = (x - xs[lo]) / d
  return a * ys[lo] + b * ys[hi] + ((a ** 3 - a) * y2[lo] + (b ** 3 - b) * y2[hi]) * d * d / 6


def _loudness_filter(num_taps, start, delta, rate):
  fs = [0.0]
  spl = [delta * 0.2]
  for f, af, lu, tf in _ISO226:
    fs.append(math.log(f))
    spl.append(_iso226_spl(start + delta, af, lu, tf) - _iso226_spl(start, af, lu, tf))
  fs.append(math.log(100000.0))
  spl.append(spl[0])
  y2 = _natural_spline(fs, spl)
  size = 8192
  while size < rate / 2:
    size <<= 1
  freqs = rate * np.arange(size // 2 + 1) / size
  gain_db = np.where(freqs < 1, spl[0], _spline_eval(fs, spl, y2, np.log(np.maximum(freqs, 1.0))))
  impulse = np.fft.irfft(10 ** (gain_db / 20), size)
  h = impulse[(size - num_taps // 2 + np.arange(num_taps)) % size]
  beta = _kaiser_beta(40 + 2.0 / 3 * abs(delta), 0.1)
  pos = 2.0 * np.arange(num_taps) / (num_taps - 1) - 1
  return h * np.i0(beta * np.sqrt(np.maximum(1 - pos * pos, 0.0))) / np.i0(beta)


def _loudness(x, sr, args):
  delta = _num(args[0]) if len(args) > 0 else -10.0
  start = _num(args[1]) if len(args) > 1 else 65.0
  if len(args) > 2:
    raise ValueError("loudness takes at most two values: gain and reference")
  if not -50 <= delta <= 15:
    raise ValueError("loudness gain must be between -50 and 15 dB")
  if not 50 <= start <= 75:
    raise ValueError("loudness reference must be between 50 and 75 phon")
  h = _loudness_filter(2 * 1023 + 1, start, delta, sr)
  data = x.detach().cpu().to(torch.float64).numpy()
  out = np.clip(_fir_same(data, h), -1.0, 1.0)
  return torch.from_numpy(np.ascontiguousarray(out)).to(x.dtype), sr


EFFECTS["loudness"] = _loudness


# ---------------------------------------------------------------------------
# biquad, fir, hilbert (sox biquad.c, fir.c, hilbert.c)


def _biquad(x, sr, args):
  if len(args) != 6:
    raise ValueError("biquad needs six coefficients: b0 b1 b2 a0 a1 a2")
  b0, b1, b2, a0, a1, a2 = (_num(a) for a in args)
  if a0 == 0:
    raise ValueError("biquad's a0 must not be zero")
  b = torch.tensor([b0 / a0, b1 / a0, b2 / a0], dtype=torch.float64)
  a = torch.tensor([1.0, a1 / a0, a2 / a0], dtype=torch.float64)
  y = _F().lfilter(x.detach().cpu().to(torch.float64), a, b, clamp=False)
  return y.clamp(-1.0, 1.0).to(x.dtype), sr


def _fir_shifted(x, h, shift):
  """y[n] = sum_i h[i] x[n + shift - i]; output keeps the input length."""
  data = x.detach().cpu().to(torch.float64).numpy()
  n = data.shape[-1]
  size = 1 << int(math.ceil(math.log2(max(n + h.shape[0] - 1, 1))))
  spec = np.fft.rfft(data, size, axis=-1) * np.fft.rfft(h, size)
  y = np.fft.irfft(spec, size, axis=-1)[..., shift:shift + n]
  return torch.from_numpy(np.ascontiguousarray(np.clip(y, -1.0, 1.0))).to(x.dtype)


def _read_coefs(path):
  values = []
  with open(path) as f:
    for line in f:
      line = line.split("#", 1)[0]
      values.extend(_num(v) for v in line.split())
  return values


def _fir(x, sr, args):
  args = [str(a) for a in args]
  if len(args) == 1:
    try:
      coefs = [float(args[0])]
    except ValueError:
      coefs = _read_coefs(args[0])
  else:
    coefs = [_num(a) for a in args]
  if not coefs:
    raise ValueError("fir needs coefficients, or a file of them")
  h = np.array(coefs, dtype=np.float64)
  return _fir_shifted(x, h, (h.shape[0] - 1) // 2), sr


def _hilbert(x, sr, args):
  args = [str(a) for a in args]
  taps = 0
  if args:
    if len(args) != 2 or args[0] != "-n":
      raise ValueError("hilbert takes only -n taps")
    taps = int(_num(args[1]))
    if taps < 3 or taps > 32767 or taps % 2 == 0:
      raise ValueError("hilbert's taps must be an odd number from 3 to 32767")
  if not taps:
    taps = int(sr / 76.5 + 2)
    taps += 1 - (taps % 2)
  k = np.arange(taps) - taps // 2
  safe = np.where(k == 0, 1, k)
  h = np.where(k % 2 == 0, 0.0, (1 - np.cos(np.pi * k)) / (np.pi * safe))
  m = taps - 1
  t = 2 * np.pi * np.arange(taps) / m
  alpha = 0.16
  h = h * ((0.5 - 0.5 * alpha) - 0.5 * np.cos(t) + 0.5 * alpha * np.cos(2 * t))
  return _fir_shifted(x, h, taps // 2), sr


# ---------------------------------------------------------------------------
# divide and oops (sox divide.c and oops.c)


def _divide(x, sr, args):
  if args:
    raise ValueError("divide takes no options")
  data = x.detach().cpu().to(torch.float64).numpy()
  out = data.copy()
  if data.shape[0] > 1:
    first = data[0]
    nonzero = first != 0
    with np.errstate(divide="ignore", invalid="ignore"):
      ratio = np.clip(data[1:] / np.where(nonzero, first, 1.0), -1.0, 1.0)
    # Where the first channel is zero, sox repeats each channel's last output.
    idx = np.where(nonzero, np.arange(first.shape[0]), -1)
    idx = np.maximum.accumulate(idx)
    held = np.where(idx >= 0, ratio[:, np.maximum(idx, 0)], 0.0)
    out[1:] = held
  return torch.from_numpy(out).to(x.dtype), sr


def _oops(x, sr, args):
  if args:
    raise ValueError("oops takes no options")
  if x.shape[0] < 2:
    raise RuntimeError("oops needs at least two channels")
  data = x.detach().cpu().to(torch.float64)
  diff = (data[0] - data[1]).clamp(-1.0, 1.0)
  return torch.stack([diff, diff]).to(x.dtype), sr


EFFECTS["biquad"] = _biquad
EFFECTS["fir"] = _fir
EFFECTS["hilbert"] = _hilbert
EFFECTS["divide"] = _divide
EFFECTS["oops"] = _oops


# ---------------------------------------------------------------------------
# firfit (sox firfit.c): an FIR fitted to gain knots read from a file


def _firfit(x, sr, args):
  if len(args) != 1:
    raise ValueError("firfit needs one knots file of 'frequency gain-dB' lines")
  values = _read_coefs(str(args[0]))
  if len(values) < 2 or len(values) % 2:
    raise ValueError("firfit's knots file needs pairs of frequency and gain")
  knots = list(zip(values[0::2], values[1::2], strict=True))
  log_freqs = [math.log(max(f, 1.0)) for f, _ in knots]
  gains = [g for _, g in knots]
  y2 = _natural_spline(log_freqs, gains)
  size = 8192
  while size < sr / 2:
    size <<= 1
  freqs = sr * np.arange(size // 2 + 1) / size
  inside = _spline_eval(log_freqs, gains, y2, np.log(np.maximum(freqs, 1.0)))
  gain_db = np.where(freqs < max(knots[0][0], 1.0), gains[0],
                     np.where(freqs > knots[-1][0], gains[-1], inside))
  num_taps = 2047
  impulse = np.fft.irfft(10 ** (gain_db / 20), size)
  h = impulse[(size - num_taps // 2 + np.arange(num_taps)) % size]
  t = 2 * np.pi * np.arange(num_taps) / (num_taps - 1)
  h = h * (0.3635819 - 0.4891775 * np.cos(t) + 0.1365995 * np.cos(2 * t)
           - 0.0106411 * np.cos(3 * t))
  return _fir_shifted(x, h, num_taps // 2), sr


# ---------------------------------------------------------------------------
# stat and stats (sox stat.c and stats.c): print statistics to stderr; the
# audio passes through unchanged.


def _as_sox_samples(x):
  """The 32-bit integer samples sox saw for a float tensor."""
  data = x.detach().cpu().to(torch.float64).numpy()
  return np.clip(np.round(data * 2.0 ** 31), -2.0 ** 31, 2.0 ** 31 - 1)


def _seqsum(values):
  """Add up in order, one by one, as sox does (NumPy's sum adds pairwise)."""
  return float(np.cumsum(values)[-1]) if values.shape[0] else 0.0


def _stat(x, sr, args):
  import sys
  args = [str(a) for a in args]
  scale = 2147483647.0
  volume = 0
  srms = False
  i = 0
  while i < len(args):
    if args[i] == "-s" and i + 1 < len(args):
      scale = _num(args[i + 1])
      i += 2
    elif args[i] == "-rms":
      srms, i = True, i + 1
    elif args[i] == "-v":
      volume, i = 1, i + 1
    elif args[i] == "-d":
      volume, i = 2, i + 1
    elif args[i] == "-freq":
      raise NotImplementedError("stat -freq is not supported by torchaudio-compat")
    else:
      raise ValueError(f"stat does not understand {args[i]!r}")
  samples = _as_sox_samples(x).T.reshape(-1) / scale  # interleaved, as sox reads it
  ct = samples.shape[0]
  if not ct:
    return x, sr
  smin, smax = float(samples.min()), float(samples.max())
  amp = max(-smin, smax)
  out = sys.stderr
  if volume == 1 and amp > 0:
    out.write("%.3f\n" % (2147483647.0 / (amp * scale)))
    return x, sr
  if volume == 2:
    out.write("\n\n")
  delta = np.abs(np.diff(samples, prepend=samples[0]))
  asum, sum1, sum2 = _seqsum(np.abs(samples)), _seqsum(samples), _seqsum(samples ** 2)
  dmin, dmax = float(delta.min()), float(delta.max())
  dsum1, dsum2 = _seqsum(delta), _seqsum(delta ** 2)
  mid = (smin + smax) / 2
  rms = math.sqrt(sum2 / ct)
  out.write("Samples read:      %12d\n" % ct)
  out.write("Length (seconds):  %12.6f\n" % (ct / sr / x.shape[0]))
  if srms:
    out.write("Scaled by rms:     %12.6f\n" % rms)
    smin, smax, mid, asum, sum1, dmin, dmax, dsum1 = (
        v / rms for v in (smin, smax, mid, asum, sum1, dmin, dmax, dsum1))
    sum2, dsum2 = sum2 / rms ** 2, dsum2 / rms ** 2
  else:
    out.write("Scaled by:         %12.1f\n" % scale)
  out.write("Maximum amplitude: %12.6f\n" % smax)
  out.write("Minimum amplitude: %12.6f\n" % smin)
  out.write("Midline amplitude: %12.6f\n" % mid)
  out.write("Mean    norm:      %12.6f\n" % (asum / ct))
  out.write("Mean    amplitude: %12.6f\n" % (sum1 / ct))
  out.write("RMS     amplitude: %12.6f\n" % math.sqrt(sum2 / ct))
  out.write("Maximum delta:     %12.6f\n" % dmax)
  out.write("Minimum delta:     %12.6f\n" % dmin)
  out.write("Mean    delta:     %12.6f\n" % (dsum1 / max(ct - 1, 1)))
  out.write("RMS     delta:     %12.6f\n" % math.sqrt(dsum2 / max(ct - 1, 1)))
  freq = math.sqrt(dsum2 / sum2) * sr / (math.pi * 2) if sum2 else 0.0
  out.write("Rough   frequency: %12d\n" % int(freq))
  if amp > 0:
    out.write("Volume adjustment: %12.3f\n" % (2147483647.0 / (amp * scale)))
  return x, sr


def _sigfigs3(number):
  text = "%#.3g" % number
  m = re.match(r"^(\d+)\.(\d*)(?:e\+?(-?\d+))?$", text)
  if not m:
    return text
  a, b, c = int(m.group(1)), m.group(2), m.group(3)
  if c is None:
    if b and int(b):
      return text
    c = 2
  else:
    a = 100 * a + int(b or 0)
    c = int(c)
  symbols = ["", "k", "M", "G", "T", "P", "E", "Z", "Y"]
  if c < len(symbols) * 3:
    if c % 3 == 0:
      return "%d.%02d%s" % (a // 100, a % 100, symbols[c // 3])
    if c % 3 == 1:
      return "%d.%d%s" % (a // 10, a % 10, symbols[c // 3])
    return "%d%s" % (a, symbols[c // 3])
  return text


def _to_db(v):
  return 20 * math.log10(v) if v > 0 else float("-inf")


def _stats_channel(ints, sr, time_constant):
  d = ints / 2.0 ** 31
  n = d.shape[0]
  mult = math.exp(-1 / time_constant / sr)
  tc_samples = int(5 * time_constant * sr + 0.5)
  # Running mean square, as sox's one-pole average.
  avg = _F().lfilter(torch.from_numpy(d * d)[None], torch.tensor([1.0, -mult], dtype=torch.float64),
                     torch.tensor([1 - mult, 0.0], dtype=torch.float64), clamp=False)[0].numpy()
  sigma_x2 = _seqsum(d * d)
  if n > tc_samples:
    window = avg[tc_samples:]
    min_s2, max_s2 = float(window.min()), float(window.max())
  else:
    min_s2 = max_s2 = sigma_x2 / n
  dmin, dmax = float(d.min()), float(d.max())

  def runs(value):
    hit = d == value
    count = int(hit.sum())
    edges = np.diff(np.concatenate([[0], hit.astype(np.int8), [0]]))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return count, float((lengths.astype(np.float64) ** 2).sum())

  min_count, min_runs = runs(dmin)
  max_count, max_runs = runs(dmax)
  mask = int(np.bitwise_or.reduce(ints.astype(np.int64) & 0xFFFFFFFF)) if n else 0
  return {"n": n, "sigma_x": _seqsum(d), "sigma_x2": sigma_x2, "min": dmin, "max": dmax,
          "min_s2": min_s2, "max_s2": max_s2, "count": min_count + max_count,
          "runs": min_runs + max_runs, "mask": mask}


def _bit_depth(mask, vmin, vmax):
  result = 32
  while result and not (mask & 1):
    result -= 1
    mask >>= 1
  x = result

  def sample(v):
    return int(np.clip(np.round(v * 2.0 ** 31), -2.0 ** 31, 2.0 ** 31 - 1)) & 0xFFFFFFFF

  m = sample(vmax)
  if vmin < 0:
    m |= (~(sample(vmin) << 1)) & 0xFFFFFFFF
  while result and not (m & 0x80000000):
    result -= 1
    m = (m << 1) & 0xFFFFFFFF
  return result, x


def _stats(x, sr, args):
  import sys
  args = [str(a) for a in args]
  scale, scale_bits, hex_bits, time_constant = 1.0, 0, False, 0.05
  i = 0
  while i < len(args):
    opt = args[i]
    if opt in ("-s", "-b", "-x", "-w") and i + 1 < len(args):
      v = _num(args[i + 1])
      if opt == "-s":
        scale = v
      elif opt == "-w":
        time_constant = v
      else:
        scale_bits, hex_bits = int(v), opt == "-x"
      i += 2
    else:
      raise ValueError(f"stats does not understand {opt!r}")
  ints = _as_sox_samples(x)
  chans = [_stats_channel(c, sr, time_constant) for c in ints]
  if not chans or not chans[0]["n"]:
    return x, sr
  out = []

  def value(v):
    if scale_bits:
      mult = 1 << (scale_bits - 1)
      v = math.floor(v * mult + 0.5)
      iv = int(min(v, mult - 1.0))
      if hex_bits:
        if v < 0:
          text = "%x" % -iv
          return " " + " " * (9 - len(text) - 1) + "-" + text
        return " %9x" % iv
      return " %9d" % iv
    return " %9.*f" % (6 if abs(scale) < 10 else 5, scale * v)

  n = len(chans) if len(chans) > 1 else 0
  cmin = min(c["min"] for c in chans)
  cmax = max(c["max"] for c in chans)
  sigma_x2 = sum(c["sigma_x2"] for c in chans)
  num = sum(c["n"] for c in chans)
  max_sigma_x = 0.0
  for c in chans:
    if abs(c["sigma_x"]) > abs(max_sigma_x):
      max_sigma_x = c["sigma_x"]
  min_s2 = min(c["min_s2"] for c in chans)
  max_s2 = max(c["max_s2"] for c in chans)
  count = sum(c["count"] for c in chans)
  run = sum(c["runs"] for c in chans)
  mask = 0
  for c in chans:
    mask |= c["mask"]
  avg_peak = sum(max(-c["min"], c["max"]) for c in chans) / len(chans)
  per = chans if n else []
  first = chans[0]

  if n == 2:
    out.append("             Overall     Left      Right\n")
  elif n:
    out.append("             Overall" + "".join("     Ch%-3d" % (k + 1) for k in range(n)) + "\n")
  out.append("DC offset " + value(max_sigma_x / first["n"]) + "".join(value(c["sigma_x"] / c["n"]) for c in per))
  out.append("\nMin level " + value(cmin) + "".join(value(c["min"]) for c in per))
  out.append("\nMax level " + value(cmax) + "".join(value(c["max"]) for c in per))
  out.append("\nPk lev dB %10.2f" % _to_db(max(-cmin, cmax))
             + "".join("%10.2f" % _to_db(max(-c["min"], c["max"])) for c in per))
  out.append("\nRMS lev dB%10.2f" % _to_db(math.sqrt(sigma_x2 / num))
             + "".join("%10.2f" % _to_db(math.sqrt(c["sigma_x2"] / c["n"])) for c in per))
  out.append("\nRMS Pk dB %10.2f" % _to_db(math.sqrt(max_s2))
             + "".join("%10.2f" % _to_db(math.sqrt(c["max_s2"])) for c in per))

  def trough(v):
    return "%10.2f" % _to_db(math.sqrt(v)) if v != 1 else "         -"

  out.append("\nRMS Tr dB " + trough(min_s2) + "".join(trough(c["min_s2"]) for c in per))
  if len(chans) > 1:
    out.append("\nCrest factor       -")
  else:
    out.append("\nCrest factor %7.2f" % (avg_peak / math.sqrt(sigma_x2 / num) if sigma_x2 else 1))
  out.append("".join("%10.2f" % (max(-c["min"], c["max"]) / math.sqrt(c["sigma_x2"] / c["n"])
                                 if c["sigma_x2"] else 1) for c in per))
  out.append("\nFlat factor%9.2f" % _to_db(run / count)
             + "".join("%10.2f" % _to_db(c["runs"] / c["count"]) for c in per))
  out.append("\nPk count %11s" % _sigfigs3(count / len(chans))
             + "".join("%10s" % _sigfigs3(float(c["count"])) for c in per))
  b1, b2 = _bit_depth(mask, cmin, cmax)
  out.append("\nBit-depth      %2d/%-2d" % (b1, b2))
  for c in per:
    b1, b2 = _bit_depth(c["mask"], c["min"], c["max"])
    out.append("     %2d/%-2d" % (b1, b2))
  out.append("\nNum samples %8s" % _sigfigs3(float(first["n"])))
  out.append("\nLength s  %10.3f" % (first["n"] / sr))
  out.append("\nScale max " + value(1.0))
  out.append("\nWindow s  %10.3f" % time_constant)
  out.append("\n")
  sys.stderr.write("".join(out))
  return x, sr


EFFECTS["firfit"] = _firfit
EFFECTS["stat"] = _stat
EFFECTS["stats"] = _stats


# ---------------------------------------------------------------------------
# synth (sox synth.c): make tones and noise, or mix or modulate the input


_SYNTH_TYPES = ("sine", "square", "sawtooth", "triangle", "trapezium", "trapetz", "exp",
                "whitenoise", "noise", "tpdfnoise", "pinknoise", "brownnoise", "pluck")
_SYNTH_NOISE = ("whitenoise", "noise", "tpdfnoise", "pinknoise", "brownnoise")
_SYNTH_COMBINE = ("create", "mix", "amod", "fmod")
_SYNTH_SWEEPS = ":+/-"  # linear, square, exponential, exponential per cycle


def _synth_freq(text):
  text = str(text).strip()
  if text.startswith("%"):
    return 440.0 * 2 ** (_num(text[1:]) / 12)
  if text.lower().endswith("k"):
    return _num(text[:-1]) * 1000
  return _num(text)


def _synth_split_freq(text):
  """Split '500-1500' into (500, '-', 1500); a leading '%-3' keeps its sign."""
  start = 1 if text[:1] in "%" and text[1:2] == "-" else 0
  start = start + 1 if text[:1] == "%" else start
  for i in range(start + 1, len(text)):
    if text[i] in _SYNTH_SWEEPS and text[i - 1] not in "eE":
      return _synth_freq(text[:i]), text[i], _synth_freq(text[i + 1:])
  f = _synth_freq(text)
  return f, None, f


def _synth_parse(args):
  args = [str(a) for a in args]
  i = 0
  if i < len(args) and args[i] == "-n":
    i += 1
  if i < len(args) and args[i] == "-j":
    raise NotImplementedError("synth -j is not supported by torchaudio-compat")
  length = None
  if i < len(args) and (args[i][:1].isdigit() or args[i][:1] == "."):
    length = args[i]
    i += 1
  master = {"type": "sine", "combine": "create", "freq": 440.0, "freq2": 440.0, "sweep": None,
            "offset": 0.0, "phase": 0.0, "p1": -1.0, "p2": -1.0, "p3": -1.0}

  def numbers(chan, i):
    for key in ("offset", "phase", "p1", "p2", "p3"):
      if i < len(args):
        try:
          chan[key] = float(args[i])
        except ValueError:
          break
        i += 1
    return i

  i = numbers(master, i)
  chans = []
  while i < len(args):
    if args[i] not in _SYNTH_TYPES:
      raise ValueError(f"synth: unknown type {args[i]!r}")
    chan = dict(master, type=args[i])
    chans.append(chan)
    i += 1
    if i < len(args) and args[i] in _SYNTH_COMBINE:
      chan["combine"] = args[i]
      i += 1
    if i < len(args) and args[i] not in _SYNTH_TYPES and not args[i].startswith("-"):
      f1, sweep, f2 = _synth_split_freq(args[i])
      if sweep is not None:
        if chan["type"] in _SYNTH_NOISE:
          raise ValueError("synth can't sweep this type")
        if length is None:
          raise ValueError("synth: duration must be given when using freq2")
      chan.update(freq=f1, freq2=f2, sweep=sweep)
      i += 1
    i = numbers(chan, i)
  if not chans:
    chans.append(dict(master))
  for chan in chans:
    for key in ("offset", "phase", "p1", "p2", "p3"):
      if chan[key] >= 0 or key == "offset":
        chan[key] = chan[key] / 100.0
  return length, chans


def _synth_defaults(chan):
  t, p1, p2, p3 = chan["type"], chan["p1"], chan["p2"], chan["p3"]
  if t in ("square", "triangle") and p1 < 0:
    p1 = 0.5
  elif t in ("trapezium", "trapetz"):
    if p1 < 0:
      p1, p2, p3 = 0.1, 0.5, 0.6
    elif p2 < 0:
      if p1 <= 0.5:
        p2 = (1 - 2 * p1) / 2
        p3 = p2 + p1
      else:
        p2, p3 = p1, 1.0
    elif p3 < 0:
      p3 = 1.0
  elif t == "exp":
    p1 = 0.5 if p1 < 0 else p1
    p2 = 1.0 if p2 < 0 else p2
  return p1, p2, p3


def _synth_wave(chan, n, sr, todo, rng):
  t = chan["type"]
  k = np.arange(n, dtype=np.float64)
  if t in _SYNTH_NOISE:
    if t in ("whitenoise", "noise"):
      return rng.uniform(-1, 1, n)
    if t == "tpdfnoise":
      return 0.5 * (rng.uniform(-1, 1, n) + rng.uniform(-1, 1, n))
    if t == "pinknoise":
      return _pink_noise(n, rng) * 1.6455  # to the level measured from 2.8's sox
    out = np.empty(n)
    last = 0.0
    steps = rng.uniform(-1, 1, n) / 16
    for j in range(n):  # brown noise: a bounded random walk
      v = last + steps[j]
      while abs(v) > 1:
        v = last + rng.uniform(-1, 1) / 16
      out[j] = last = v
    return out
  if t == "pluck":
    raise NotImplementedError("synth pluck is not supported by torchaudio-compat")
  f, f2, sweep = chan["freq"], chan["freq2"], chan["sweep"]
  elapsed = k / sr
  if sweep is None or sweep == ":":
    mult = (f2 - f) / todo / 2 if todo else 0.0
    phase = (f + k * mult) * k / sr  # sox's macro: (f + n * mult) * n / rate
  elif sweep == "+":
    mult = math.sqrt(abs(f2 - f)) / todo / math.sqrt(3.0) if todo else 0.0
    if f > f2:
      mult = -mult
    phase = (f + np.sign(mult) * (k * mult) ** 2) * k / sr
  elif sweep == "/":
    if f * f2 == 0:
      raise ValueError("synth: invalid frequency for exponential sweep")
    mult = math.log(f2 / f) / todo * sr if todo else 1.0
    phase = (f / mult) * np.exp(mult * k / sr)
  else:
    if f * f2 == 0:
      raise ValueError("synth: invalid frequency for exponential sweep")
    mult = (math.log(f2) - math.log(f)) / todo if todo else 1.0
    phase = np.empty(n)
    start = 0.0
    for j in range(n):
      fj = f * math.exp(j * mult)
      cyc = elapsed[j] - start
      if fj * cyc >= 1:
        start += 1 / fj
        cyc = elapsed[j] - start
      phase[j] = fj * cyc
  phase = np.fmod(phase + chan["phase"], 1.0)
  p1, p2, p3 = _synth_defaults(chan)
  if t == "sine":
    return np.sin(2 * np.pi * phase)
  if t == "square":
    return -1.0 + 2.0 * (phase < p1)
  if t == "sawtooth":
    return -1.0 + 2.0 * phase
  if t == "triangle":
    return np.where(phase < p1, -1 + 2 * phase / p1, 1 - 2 * (phase - p1) / (1 - p1))
  if t in ("trapezium", "trapetz"):
    return np.select([phase < p1, phase < p2, phase < p3],
                     [-1 + 2 * phase / p1, 1.0, 1 - 2 * (phase - p2) / (p3 - p2)], -1.0)
  base = 10 ** (p2 * -100 / 20)  # exp
  rise = base * np.exp(phase * math.log(1 / base) / p1)
  fall = base * np.exp((1 - phase) * math.log(1 / base) / (1 - p1))
  return np.where(phase < p1, rise, fall) * 2 - 1


def _pink_noise(n, rng, rows=16):
  """Voss-McCartney pink noise, as sox uses (Phil Burk's algorithm)."""
  out = np.empty(n)
  table = np.zeros(rows)
  running = 0.0
  counter = 0
  scale = 1.0 / ((rows + 1) * (1 << 23))
  for j in range(n):
    counter = (counter + 1) & ((1 << rows) - 1)
    if counter:
      zeros = (counter & -counter).bit_length() - 1
      new = rng.integers(-(1 << 23), 1 << 23)
      running += new - table[zeros]
      table[zeros] = new
    out[j] = (running + rng.integers(-(1 << 23), 1 << 23)) * scale
  return out


def _synth(x, sr, args):
  from .sox_effects import _time_samples
  length, specs = _synth_parse(args)
  n_in = x.shape[-1]
  todo = _time_samples(length, sr) if length is not None else n_in
  n = min(todo, n_in) if length is not None else n_in
  data = x.detach().cpu().to(torch.float64).numpy()[:, :n]
  rng = np.random.default_rng()
  out = np.empty_like(data)
  for c in range(data.shape[0]):
    chan = specs[c % len(specs)]
    wave = _synth_wave(chan, n, sr, todo, rng)
    wave = wave * (1 - abs(chan["offset"])) + chan["offset"]
    combine = chan["combine"]
    if combine == "create":
      out[c] = wave
    elif combine == "mix":
      out[c] = (wave + data[c]) / 2
    elif combine == "amod":
      out[c] = (wave + 1) * data[c] / 2
    else:
      out[c] = wave * data[c]
  out = np.clip(out, -1.0, 1.0)
  return torch.from_numpy(np.ascontiguousarray(out)).to(x.dtype), sr


EFFECTS["synth"] = _synth


# ---------------------------------------------------------------------------
# mcompand (sox mcompand.c): split into bands with Linkwitz-Riley crossovers,
# compand each band, and add the bands back up.


def _crossover(data, sr, freq):
  w0 = 2 * math.pi * freq / sr
  alpha = math.sin(w0) / (2 * math.sqrt(0.5))
  cw = math.cos(w0)
  a = np.array([1 + alpha, -2 * cw, 1 - alpha])
  lp = np.array([(1 - cw) / 2, 1 - cw, (1 - cw) / 2]) / a[0]
  hp = np.array([(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]) / a[0]
  a = a / a[0]
  # Fourth order: each Butterworth biquad squared.
  a4 = torch.from_numpy(np.convolve(a, a))
  lfilter = _F().lfilter
  t = torch.from_numpy(data)
  low = lfilter(t, a4, torch.from_numpy(np.convolve(lp, lp)), clamp=False).numpy()
  high = lfilter(t, a4, torch.from_numpy(np.convolve(hp, hp)), clamp=False).numpy()
  return low, high


def _mcompand(x, sr, args):
  args = [str(a) for a in args]
  if len(args) % 2 == 0:
    raise ValueError("mcompand needs bands separated by crossover frequencies")
  bands = args[0::2]
  freqs = [_freq_value(f) for f in args[1::2]]
  if any(f2 <= f1 for f1, f2 in zip(freqs, freqs[1:], strict=False)):
    raise ValueError("mcompand: crossover frequencies must rise")
  rest = x.detach().cpu().to(torch.float64).numpy()
  total = np.zeros_like(rest)
  for k, band in enumerate(bands):
    if k < len(freqs):
      part, rest = _crossover(rest, sr, freqs[k])
    else:
      part = rest
    y, _ = _compand(torch.from_numpy(part), sr, band.split())
    total += y.numpy()
  return torch.from_numpy(np.clip(total, -1.0, 1.0)).to(x.dtype), sr


EFFECTS["mcompand"] = _mcompand


# ---------------------------------------------------------------------------
# bend (sox bend.c): pitch bends with Stephan Bernsee's phase-vocoder pitch
# shifter. sox keeps most of its buffers in 32-bit floats; so does this port.


def _bend_parse(specs, sr, length):
  from .sox_effects import _position
  bends = []
  last = 0
  for spec in specs:
    parts = str(spec).split(",")
    if len(parts) != 3:
      raise ValueError(f"bend: expected start,cents,end, got {spec!r}")
    start = _position(parts[0], sr, length, last)
    cents = _num(parts[1])
    if cents == 0:
      raise ValueError("bend: cents must not be zero")
    end = _position(parts[2], sr, length, start)
    if end < start:
      raise ValueError(f"bend {len(bends) + 1} has negative width")
    if bends and start < bends[-1][0]:
      raise ValueError(f"bend {len(bends) + 1} overlaps with previous one")
    bends.append((start, cents, end - start))
    last = end  # a relative start counts from the end of the bend before
  return bends


def _bend_channel(sig, sr, bends, frame_rate, ovsamp):
  f32 = np.float32
  n = int(sr / frame_rate + 0.5)
  size = 2
  while n > 2:
    size <<= 1
    n >>= 1
  half = size // 2
  step = size // ovsamp
  freq_per_bin = sr / size
  expct = 2.0 * math.pi * step / size
  latency = size - step
  window = -0.5 * np.cos(2 * np.pi * np.arange(size) / size) + 0.5
  bins = np.arange(half + 1)
  in_fifo = np.zeros(size, f32)
  out_fifo = np.zeros(size, f32)
  accum = np.zeros(size, f32)
  last_phase = np.zeros(half + 1, f32)
  sum_phase = np.zeros(half + 1, f32)
  shift = 1.0
  bends_pos = 0
  rover = latency
  x = sig.astype(f32)
  out = np.empty(sig.shape[0], f32)
  in_pos = 0
  for i in range(sig.shape[0]):
    in_pos += 1
    in_fifo[rover] = x[i]
    out[i] = out_fifo[rover - latency]
    rover += 1
    if rover < size:
      continue
    pitch = f32(shift)
    if bends_pos < len(bends) and in_pos >= bends[bends_pos][0] + bends[bends_pos][2]:
      shift *= 2.0 ** (bends[bends_pos][1] / 1200)
      pitch = f32(shift)
      bends_pos += 1
    if bends_pos < len(bends) and in_pos >= bends[bends_pos][0]:
      start, cents, dur = bends[bends_pos]
      progress = (in_pos - start) / dur
      progress = (1 - math.cos(math.pi * progress)) * cents * (0.5 / 1200)
      pitch = f32(shift * 2.0 ** progress)
    rover = latency
    spec = np.fft.fft(in_fifo.astype(np.float64) * window)[:half + 1]
    magn = (2.0 * np.abs(spec)).astype(f32)
    phase = np.arctan2(spec.imag, spec.real)
    tmp = phase - last_phase
    last_phase = phase.astype(f32)
    tmp = tmp - bins * expct
    qpd = np.trunc(tmp / math.pi).astype(np.int64)
    qpd = np.where(qpd >= 0, qpd + (qpd & 1), qpd - (qpd & 1))
    tmp = tmp - math.pi * qpd
    tmp = ovsamp * tmp / (2.0 * math.pi)
    ana_freq = (bins * freq_per_bin + tmp * freq_per_bin).astype(f32)
    syn_magn = np.zeros(half + 1, f32)
    syn_freq = np.zeros(half + 1, f32)
    index = (bins.astype(f32) * pitch).astype(np.int64)
    keep = index <= half
    np.add.at(syn_magn, index[keep], magn[keep])
    # The last source bin that maps to a target wins, as in sox's loop.
    syn_freq[index[keep]] = ana_freq[keep] * pitch
    tmp = syn_freq.astype(np.float64) - bins * freq_per_bin
    tmp /= freq_per_bin
    tmp = 2.0 * math.pi * tmp / ovsamp
    tmp += bins * expct
    sum_phase = (sum_phase.astype(np.float64) + tmp).astype(f32)
    ph = sum_phase.astype(np.float64)
    full = np.zeros(size, np.complex128)
    full[:half + 1] = syn_magn * (np.cos(ph) + 1j * np.sin(ph))
    time = np.fft.ifft(full).real * size
    accum = (accum + (2.0 * window * time / (half * ovsamp))).astype(f32)
    out_fifo[:step] = accum[:step]
    accum[:size - step] = accum[step:].copy()
    accum[size - step:] = 0
    in_fifo[:latency] = in_fifo[step:step + latency].copy()
  return out


def _bend(x, sr, args):
  args = [str(a) for a in args]
  frame_rate, ovsamp = 25, 16
  i = 0
  while i < len(args) and args[i] in ("-f", "-o") and i + 1 < len(args):
    if args[i] == "-f":
      frame_rate = int(_num(args[i + 1]))
    else:
      ovsamp = int(_num(args[i + 1]))
    i += 2
  if not 10 <= frame_rate <= 80 or not 4 <= ovsamp <= 32:
    raise ValueError("bend: -f must be 10 to 80 and -o 4 to 32")
  bends = _bend_parse(args[i:], sr, x.shape[-1])
  if not any(d for _, _, d in bends):
    return x, sr
  data = x.detach().cpu().to(torch.float64).numpy()
  out = np.stack([_bend_channel(c, sr, bends, frame_rate, ovsamp) for c in data])
  out = np.clip(out.astype(np.float64), -1.0, 1.0)
  return torch.from_numpy(out).to(x.dtype), sr


EFFECTS["bend"] = _bend
