# Copyright (c) 2017 Facebook Inc. (Soumith Chintala). BSD 2-Clause License.
# Copied from torchaudio 2.8.0 (torchaudio/_backend/common.py) for torchaudio-compat.
"""AudioMetaData, the return type of ``torchaudio.info``."""


class AudioMetaData:
  """Return type of ``torchaudio.info``.

  Attributes: sample_rate, num_frames, num_channels, bits_per_sample (0 for lossy
  formats or when it cannot be inferred), and encoding, one of PCM_S, PCM_U, PCM_F,
  FLAC, ULAW, ALAW, MP3, VORBIS, AMR_WB, AMR_NB, OPUS, HTK, AAC, or UNKNOWN.
  """

  def __init__(self, sample_rate: int, num_frames: int, num_channels: int,
               bits_per_sample: int, encoding: str):
    self.sample_rate = sample_rate
    self.num_frames = num_frames
    self.num_channels = num_channels
    self.bits_per_sample = bits_per_sample
    self.encoding = encoding

  def __str__(self):
    return (
        f"AudioMetaData("
        f"sample_rate={self.sample_rate}, "
        f"num_frames={self.num_frames}, "
        f"num_channels={self.num_channels}, "
        f"bits_per_sample={self.bits_per_sample}, "
        f"encoding={self.encoding}"
        f")"
    )

  __repr__ = __str__
