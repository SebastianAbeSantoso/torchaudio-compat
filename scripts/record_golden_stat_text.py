"""Record what sox's stat and stats print, with torchaudio 2.8 (or with the shim)."""
import json, os, sys, tempfile, warnings
warnings.simplefilter("ignore")
import torch, torchaudio

out = sys.argv[1]
g = torch.Generator().manual_seed(0)
sr = 16000
t = torch.arange(sr) / sr
mono = (0.4 * torch.sin(2 * torch.pi * 330 * t) * torch.sin(2 * torch.pi * 2 * t).abs()
        + 0.02 * torch.randn(sr, generator=g)).unsqueeze(0)
stereo = torch.cat([mono, torch.roll(mono, 400, 1) * 0.8])
CASES = {
    "stat_m": (mono, ["stat"]), "stat_s": (stereo, ["stat"]), "stat_v": (mono, ["stat", "-v"]),
    "stat_rms": (mono, ["stat", "-rms"]), "stats_m": (mono, ["stats"]),
    "stats_s": (stereo, ["stats"]), "stats_w": (mono, ["stats", "-w", "0.02"]),
    "stats_b": (mono, ["stats", "-b", "16"]), "stats_x": (mono, ["stats", "-x", "16"]),
    "stats_s2": (mono, ["stats", "-s", "2"]),
}
res = {"version": torchaudio.__version__, "text": {}}
for key, (x, effect) in CASES.items():
    # libsox writes to file descriptor 2, so capture that rather than sys.stderr.
    with tempfile.TemporaryFile("w+") as f:
        sys.stderr.flush()
        saved = os.dup(2)
        os.dup2(f.fileno(), 2)
        old_stderr = sys.stderr
        sys.stderr = os.fdopen(os.dup(2), "w")
        try:
            torchaudio.sox_effects.apply_effects_tensor(x, sr, [effect])
        finally:
            sys.stderr.flush()
            sys.stderr.close()
            sys.stderr = old_stderr
            os.dup2(saved, 2)
            os.close(saved)
        f.seek(0)
        res["text"][key] = f.read()
json.dump(res, open(out, "w"), indent=1)
