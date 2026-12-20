"""Record more sox effects with torchaudio 2.8 (or with the shim) for tests/golden."""
import json, sys, warnings
warnings.simplefilter("ignore")
import torch, torchaudio

out = sys.argv[1]
g = torch.Generator().manual_seed(0)
sr = 16000
t = torch.arange(sr) / sr
mono = (0.4 * torch.sin(2 * torch.pi * 330 * t) * torch.sin(2 * torch.pi * 2 * t).abs()
        + 0.02 * torch.randn(sr, generator=g)).unsqueeze(0)
stereo = torch.cat([mono, torch.roll(mono, 400, 1) * 0.8])
tone = lambda s: 0.5 * torch.sin(2 * torch.pi * 440 * torch.arange(int(s * sr)) / sr)
z = lambda s: torch.zeros(int(s * sr))
gapped = torch.cat([z(0.3), tone(0.5), z(0.2), tone(0.3), z(0.4)]).unsqueeze(0)
speech = mono.clone(); speech[:, :4000] *= 0.001
ratio = torch.cat([mono + 0.5 * (mono.abs() > 0.3), 0.3 * mono, -0.2 * torch.roll(mono, 50, 1)])

def summary(x):
    x64 = x.to(torch.float64)
    return {"shape": list(x.shape), "dtype": str(x.dtype)[6:], "sum": float(x64.sum()),
            "abssum": float(x64.abs().sum()), "head": [float(v) for v in x64.flatten()[:6]],
            "max": float(x64.abs().max()) if x.numel() else 0.0}

CASES = {
    "reverb_mono": ("mono", [["reverb"]]),
    "reverb_mono_nodepth": ("mono", [["reverb", "50", "50", "100", "0"]]),
    "reverb_stereo_wet": ("stereo", [["reverb", "-w"]]),
    "reverb_stereo_args": ("stereo", [["reverb", "80", "30", "50", "60", "20", "-3"]]),
    "reverb_stereo_nodepth": ("stereo", [["reverb", "70", "50", "100", "0", "10"]]),
    "silence_lead": ("gapped", [["silence", "1", "0.1", "1%"]]),
    "silence_both": ("gapped", [["silence", "1", "0.1", "1%", "-1", "0.1", "1%"]]),
    "silence_l": ("gapped", [["silence", "-l", "1", "0.1", "1%", "-1", "0.15", "1%"]]),
    "vad": ("speech", [["vad"]]),
    "vad_t": ("speech", [["vad", "-t", "5"]]),
    "echo": ("mono", [["echo", "0.8", "0.9", "100", "0.3"]]),
    "echo2": ("mono", [["echo", "0.8", "0.88", "60", "0.4", "120", "0.3"]]),
    "echos": ("mono", [["echos", "0.8", "0.7", "100", "0.25", "200", "0.3"]]),
    "compand": ("mono", [["compand", "0.3,1", "6:-70,-60,-20", "-5", "-90", "0.2"]]),
    "compand2": ("mono", [["compand", "0.02,0.20", "-60,-60,-30,-10,-20,-8,-5,-8,-2,-8", "-8", "-7", "0.05"]]),
    "phaser": ("mono", [["phaser", "0.8", "0.74", "3", "0.4", "0.5", "-t"]]),
    "flanger": ("mono", [["flanger"]]),
    "chorus": ("mono", [["chorus", "0.7", "0.9", "55", "0.4", "0.25", "2", "-t"]]),
    "tremolo": ("mono", [["tremolo", "6", "50"]]),
    "repeat": ("mono", [["repeat", "2"]]),
    "delay": ("stereo", [["delay", "0.1", "0.2"]]),
    "swap": ("stereo", [["swap"]]),
    "downsample": ("mono", [["downsample", "2"]]),
    "upsample": ("mono", [["upsample", "2"]]),
    "stretch": ("mono", [["stretch", "1.2"]]),
    "sinc_band": ("mono", [["sinc", "300-3k"]]),
    "sinc_low": ("mono", [["sinc", "-1k"]]),
    "earwax": ("stereo44", [["earwax"]]),
    "loudness": ("mono", [["loudness", "-10"]]),
    "loudness_ref": ("mono", [["loudness", "-6", "70"]]),
    "loudness_stereo": ("stereo", [["loudness"]]),
    "sinc_high": ("mono", [["sinc", "1k"]]),
    "sinc_reject": ("mono", [["sinc", "3k-300"]]),
    "sinc_opts": ("mono", [["sinc", "-a", "60", "-t", "200", "-1k"]]),
    "sinc_stereo": ("stereo", [["sinc", "-1k", "-t", "200"]]),
    "stretch_slow": ("mono", [["stretch", "0.8", "30"]]),
    "noisered": ("mono", [["noisered"]]),
    "biquad": ("stereo", [["biquad", "0.5", "0.3", "0.1", "1", "-0.2", "0.1"]]),
    "fir": ("mono", [["fir", "0.1", "0.2", "0.3", "0.4"]]),
    "fir_odd": ("stereo", [["fir", "0.25", "0.5", "0.25", "-0.1", "0.05"]]),
    "hilbert": ("mono", [["hilbert"]]),
    "hilbert_n": ("stereo", [["hilbert", "-n", "31"]]),
    "divide": ("ratio", [["divide"]]),
    "oops": ("stereo", [["oops"]]),
    "oops_mono": ("mono", [["oops"]]),
    "highpass_q": ("mono", [["highpass", "500", "2q"]]),
    "band": ("mono", [["band", "1000", "200"]]),
    "tutorial_chain": ("mono", [["lowpass", "-1", "300"], ["speed", "0.8"], ["rate", "16000"], ["reverb", "-w"]]),
}
sig = {"mono": mono, "stereo": stereo, "gapped": gapped, "speech": speech, "ratio": ratio}
res = {"version": torchaudio.__version__, "effects": {}}
for k, (src, eff) in CASES.items():
    x, rate = (torch.nn.functional.pad(stereo, (0, 0)), 44100) if src == "stereo44" else (sig[src], sr)
    try:
        y, osr = torchaudio.sox_effects.apply_effects_tensor(x, rate, eff)
        res["effects"][k] = {"out": summary(y), "sr": osr}
    except Exception as e:  # noqa
        res["effects"][k] = {"error": type(e).__name__, "msg": str(e)[:200]}
json.dump(res, open(out, "w"), indent=1)
print({k: (v.get("out", {}).get("shape"), v.get("sr"), v.get("error")) for k, v in res["effects"].items()})
