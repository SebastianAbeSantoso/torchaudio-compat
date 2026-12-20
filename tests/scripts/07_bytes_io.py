# Loading from bytes, as code that reads from S3, HTTP or a database does.
import io, sys
import torchaudio

with open(sys.argv[1] + "/vorbis_stereo_44k.ogg", "rb") as f:
    data = f.read()
waveform, sr = torchaudio.load(io.BytesIO(data))
print(waveform.shape, sr)
