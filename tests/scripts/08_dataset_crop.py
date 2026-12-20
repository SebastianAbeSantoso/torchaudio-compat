# A Dataset that reads random crops with frame_offset/num_frames.
import glob, random, sys
import torch
import torchaudio

class Crops(torch.utils.data.Dataset):
    def __init__(self, root, seconds=0.5):
        self.files = sorted(glob.glob(root + "/*.wav"))
        self.seconds = seconds

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        info = torchaudio.info(self.files[i])
        n = int(self.seconds * info.sample_rate)
        start = random.randint(0, info.num_frames - n)
        x, sr = torchaudio.load(self.files[i], frame_offset=start, num_frames=n)
        return x.mean(0), sr

ds = Crops(sys.argv[1])
for x, sr in ds:
    assert x.shape[0] == sr // 2
print(len(ds), "crops ok")
