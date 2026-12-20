"""Record torchaudio results on the test files (run with torchaudio 2.8, or with the shim)."""
import glob, json, os, sys, warnings
warnings.simplefilter("ignore")
import torch, torchaudio

data, out = sys.argv[1], sys.argv[2]

def summary(t):
  t64 = t.to(torch.float64)
  return {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
          "sum": float(t64.sum()), "abssum": float(t64.abs().sum()),
          "head": [float(v) for v in t64.flatten()[:6]]}

def safe(fn):
  try:
    return fn()
  except Exception as e:  # noqa: BLE001
    return {"error": type(e).__name__, "msg": str(e)[:160]}

res = {"version": torchaudio.__version__, "files": {}, "effects": {}, "save": {}}
backends = [None] + [b for b in ("soundfile", "ffmpeg", "sox") if b in torchaudio.list_audio_backends()]
for path in sorted(glob.glob(os.path.join(data, "*"))):
  name = os.path.basename(path)
  r = {}
  for b in backends:
    key = b or "default"
    def info():
      m = torchaudio.info(path, backend=b)
      return {"sample_rate": m.sample_rate, "num_frames": m.num_frames, "num_channels": m.num_channels,
              "bits_per_sample": m.bits_per_sample, "encoding": m.encoding}
    r[key] = {
        "info": safe(info),
        "load": safe(lambda: dict(summary(torchaudio.load(path, backend=b)[0]), sr=torchaudio.load(path, backend=b)[1])),
        "load_int": safe(lambda: summary(torchaudio.load(path, normalize=False, backend=b)[0])),
        "load_slice": safe(lambda: summary(torchaudio.load(path, frame_offset=100, num_frames=500, backend=b)[0])),
        "load_cl": safe(lambda: summary(torchaudio.load(path, channels_first=False, backend=b)[0])),
    }
  res["files"][name] = r

torch.manual_seed(0)
wave = torch.sin(torch.linspace(0, 2000, 16000)).unsqueeze(0).repeat(2, 1) * 0.5
EFFECTS = {
    "gain": [["gain", "-6"]], "vol": [["vol", "0.5"]], "rate": [["rate", "8000"]],
    "speed": [["speed", "1.25"], ["rate", "16000"]], "tempo": [["tempo", "0.8"]],
    "pitch": [["pitch", "300"], ["rate", "16000"]], "channels1": [["channels", "1"]],
    "remix1": [["remix", "1"]], "trim": [["trim", "0.1", "0.5"]], "pad": [["pad", "0.1", "0.2"]],
    "fade": [["fade", "q", "0.2", "1", "0.3"]], "highpass": [["highpass", "300"]],
    "lowpass": [["lowpass", "2000"]], "bandpass": [["bandpass", "1000", "100h"]],
    "equalizer": [["equalizer", "1000", "1q", "5"]], "dither": [["dither"]],
    "reverse": [["reverse"]], "chain": [["lowpass", "-1", "300"], ["speed", "0.8"], ["rate", "16000"], ["reverb", "-w"]],
}
for k, eff in EFFECTS.items():
  res["effects"][k] = safe(lambda: dict(zip(["out", "sr"], (summary(torchaudio.sox_effects.apply_effects_tensor(wave, 16000, eff)[0]),
                                                            torchaudio.sox_effects.apply_effects_tensor(wave, 16000, eff)[1]))))
res["effect_names_count"] = safe(lambda: len(torchaudio.sox_effects.effect_names()))

import tempfile
for fmt, kw in [("wav", {}), ("wav", {"encoding": "PCM_S", "bits_per_sample": 16}), ("wav", {"encoding": "PCM_F"}),
                ("flac", {}), ("wav", {"encoding": "ULAW", "bits_per_sample": 8})]:
  key = fmt + str(kw)
  def save():
    with tempfile.TemporaryDirectory() as d:
      p = os.path.join(d, "x." + fmt)
      torchaudio.save(p, wave, 16000, **kw)
      m = torchaudio.info(p)
      return {"info": [m.sample_rate, m.num_frames, m.num_channels, m.bits_per_sample, m.encoding],
              "back": summary(torchaudio.load(p)[0])}
  res["save"][key] = safe(save)
json.dump(res, open(out, "w"), indent=1)
print("files", len(res["files"]), "effects ok", sum("error" not in v for v in res["effects"].values()))
