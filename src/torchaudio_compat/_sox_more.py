# Copyright 2026 The torchaudio-compat authors.
# SPDX-License-Identifier: BSD-2-Clause
"""More sox effects: reverb, silence, vad, echo, echos, phaser, flanger, tremolo,
repeat, delay, swap, downsample, upsample and band.

reverb and silence follow the algorithms of sox 14.4 (reverb.c, by Rob Sykes,
and silence.c, by Chris Bagwell), re-implemented here from their published
behavior; the filters run block by block in NumPy so long files stay fast.
"""
import math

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
