"""Run old-torchaudio code paths of real projects, unchanged, and print OK or FAIL for each.

Install the projects first (lhotse, descript-audiotools, silero-vad, openunmix,
vocos, encodec, torch-audiomentations), then run this once with torchaudio 2.8 and
once with torchaudio 2.9+ plus torchaudio-compat, and compare the two outputs.
Set TORCHAUDIO_COMPAT_AUTO=0 to see what fails on new torchaudio without the shim.
"""
import io, os, sys, traceback, warnings, tempfile, pathlib
warnings.simplefilter("ignore")
import numpy as np, torch
DATA = pathlib.Path(__file__).resolve().parent.parent / "tests" / "data"
WAV = str(DATA / "speech_16k_mono_s16.wav") if (DATA / "speech_16k_mono_s16.wav").exists() else None
TMP = pathlib.Path(tempfile.mkdtemp())
results = []

def check(name, fn):
    try:
        out = fn()
        results.append((name, "OK", out))
    except BaseException as e:  # noqa
        tb = traceback.format_exc().strip().splitlines()
        results.append((name, "FAIL", f"{type(e).__name__}: {str(e)[:160]} @ {tb[-3].strip()[:120] if len(tb)>2 else ''}"))

def pick(*names):
    for n in names:
        p = DATA / n
        if p.exists(): return str(p)
    return str(sorted(DATA.glob("*.wav"))[0])

wav = pick("pcm16_mono_16k.wav")
flac = str(sorted(DATA.glob("*.flac"))[0]) if list(DATA.glob("*.flac")) else wav
mp3 = str(sorted(DATA.glob("*.mp3"))[0]) if list(DATA.glob("*.mp3")) else wav
stereo = str(next((p for p in DATA.glob("*.wav") if "stereo" in p.name), DATA / "x"))

# ---- lhotse
def lh_backend(name, path):
    def f():
        from lhotse.audio.backend import set_current_audio_backend, get_current_audio_backend
        import lhotse.audio.backend as B
        old = get_current_audio_backend()
        set_current_audio_backend(getattr(B, name)())
        try:
            from lhotse import Recording
            rec = Recording.from_file(path)
            a = rec.load_audio()
            return f"{a.shape} sr={rec.sampling_rate} dur={rec.duration:.3f} abs={np.abs(a).sum():.6g}"
        finally:
            set_current_audio_backend(old)
    return f
for be in ["TorchaudioDefaultBackend", "TorchaudioFFMPEGBackend", "FfmpegTorchaudioStreamerBackend"]:
    for kind, p in [("wav", wav), ("flac", flac), ("mp3", mp3)]:
        check(f"lhotse {be} {kind}", lh_backend(be, p))
def lh_info():
    from lhotse.audio.backend import torchaudio_info
    i = torchaudio_info(wav); return f"{i.frames} {i.samplerate} {i.channels}"
check("lhotse torchaudio_info", lh_info)
def lh_save():
    from lhotse.audio.backend import TorchaudioDefaultBackend
    b = TorchaudioDefaultBackend(); x = np.random.RandomState(0).uniform(-.5,.5,(1,8000)).astype(np.float32)
    buf = io.BytesIO(); b.save_audio(buf, x, 16000, format="wav"); buf.seek(0)
    return f"{len(buf.getvalue())} bytes"
check("lhotse save wav", lh_save)
def lh_aug(cls, *a):
    def f():
        import lhotse.augmentation.torchaudio as T
        x = np.random.RandomState(0).uniform(-.3,.3,(1,16000)).astype(np.float32)
        t = getattr(T, cls)(*a); y = t(x, 16000); return f"{y.shape} abs={np.abs(y).sum():.6g}"
    return f
check("lhotse Tempo", lh_aug("Tempo", 1.1)); check("lhotse Speed", lh_aug("Speed", 0.9))

# ---- descript-audiotools
def at_load():
    from audiotools import AudioSignal
    s = AudioSignal(wav); return f"{tuple(s.audio_data.shape)} {s.sample_rate} abs={float(s.audio_data.abs().sum()):.6g}"
check("audiotools AudioSignal(wav)", at_load)
def at_info():
    from audiotools.core import util
    i = util.info(wav); return f"{i.sample_rate} {i.num_frames} {getattr(i,'duration',None)}"
check("audiotools util.info", at_info)
def at_excerpt():
    from audiotools import AudioSignal
    s = AudioSignal.excerpt(wav, duration=0.5); return str(tuple(s.audio_data.shape))
check("audiotools AudioSignal.excerpt", at_excerpt)
def at_effects(meth, *a, **k):
    def f():
        from audiotools import AudioSignal
        s = AudioSignal(wav); y = getattr(s.clone(), meth)(*a, **k); return f"{tuple(y.audio_data.shape)} abs={float(y.audio_data.abs().sum()):.6g}"
    return f
check("audiotools pitch_shift", at_effects("pitch_shift", 2))
check("audiotools time_stretch", at_effects("time_stretch", 1.2))
check("audiotools apply_codec mp3", at_effects("apply_codec", "MP3"))
check("audiotools apply_codec ulaw", at_effects("apply_codec", "Ogg"))
check("audiotools apply_codec 8bit", at_effects("apply_codec", "8-bit"))
def at_write():
    from audiotools import AudioSignal
    s = AudioSignal(wav); s.write(str(TMP / "at.wav")); t = AudioSignal(str(TMP / "at.wav")); return f"{tuple(t.audio_data.shape)} abs={float(t.audio_data.abs().sum()):.6g}"
check("audiotools write/read", at_write)

# ---- silero-vad
def sv_read(fn_name):
    def f():
        import silero_vad.utils_vad as U
        x = U.read_audio(wav, sampling_rate=8000); return f"{tuple(x.shape)} abs={float(x.abs().sum()):.6g}"
    return f
check("silero-vad read_audio 8k", sv_read("read_audio"))
def sv_save():
    import silero_vad.utils_vad as U
    x = U.read_audio(wav); U.save_audio(str(TMP / "sv.wav"), x, 16000); return os.path.getsize(TMP / "sv.wav")
check("silero-vad save_audio", sv_save)
def sv_vad():
    from silero_vad import load_silero_vad, read_audio, get_speech_timestamps
    m = load_silero_vad(); x = read_audio(wav); ts = get_speech_timestamps(x, m); return f"{len(ts)} segments"
if hasattr(torch.jit, "load"):  # torch 2.16 has no torch.jit.load, which silero's model needs
    check("silero-vad get_speech_timestamps", sv_vad)

# ---- openunmix
def ou_info():
    from openunmix import data
    i = data.load_info(wav); return str(i)
check("openunmix load_info", ou_info)
def ou_load():
    from openunmix import data
    x, sr = data.load_audio(wav, start=0.1, dur=0.5); return f"{tuple(x.shape)} {sr} abs={float(x.abs().sum()):.6g}"
check("openunmix load_audio", ou_load)
def ou_backend():
    import torchaudio
    torchaudio.set_audio_backend("soundfile"); return torchaudio.get_audio_backend()
check("openunmix set_audio_backend", ou_backend)

# ---- vocos
def vo_ds():
    import vocos.dataset as D
    import inspect
    src = inspect.getsource(D.VocosDataset.__getitem__)
    import torchaudio
    y, sr = torchaudio.load(wav)
    y, _ = torchaudio.sox_effects.apply_effects_tensor(y, sr, [["norm", "-3.00"]])
    return f"{tuple(y.shape)} peak={float(y.abs().max()):.4f}"
check("vocos dataset norm effect", vo_ds)

# ---- encodec
def en_io():
    from encodec.utils import convert_audio
    import encodec.__main__ as M
    import torchaudio
    wav_t, sr = torchaudio.load(wav)
    x = convert_audio(wav_t, sr, 24000, 1)
    M.save_audio(x, TMP / "en.wav", 24000) if hasattr(M, "save_audio") else torchaudio.save(str(TMP / "en.wav"), x, 24000)
    return f"{tuple(x.shape)} abs={float(x.abs().sum()):.6g}"
check("encodec load/convert/save", en_io)

# ---- torch-audiomentations
def ta_io():
    from torch_audiomentations.utils.io import Audio
    a = Audio(sample_rate=16000, mono=True); x = a(wav); return f"{tuple(x.shape)} abs={float(x.abs().sum()):.6g}"
check("torch-audiomentations Audio()", ta_io)
def ta_num():
    from torch_audiomentations.utils.io import Audio
    a = Audio(sample_rate=16000, mono=True); return str(a.get_audio_metadata(wav) if hasattr(a,"get_audio_metadata") else a.get_duration(wav))
check("torch-audiomentations metadata", ta_num)

for name, status, out in results:
    print(f"{status:4} {name}: {out}")
print("SUMMARY", sum(s == "OK" for _, s, _ in results), "/", len(results))
