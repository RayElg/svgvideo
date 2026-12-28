"""Frames on disk (512 px squares) and painter shape fields."""
import glob, os, random
import numpy as np
import torch
from PIL import Image


def square512(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((512, 512), Image.LANCZOS)


class Frames:
    """data/frames/<video>/<i:05d>.jpg, consecutive from 0."""

    def __init__(self, root):
        self.root = root
        self.videos = {}
        for d in sorted(os.listdir(root)):
            n = len(glob.glob(os.path.join(root, d, "*.jpg")))
            if n:
                self.videos[d] = n

    def load(self, vid, idx, device):
        out = [torch.from_numpy(np.asarray(Image.open(os.path.join(self.root, vid, f"{i:05d}.jpg"))).copy()) for i in idx]
        return torch.stack(out).to(device).permute(0, 3, 1, 2).float() / 255


class Fields:
    """Shards data/fields/*.pt, each a list of dict(vid, f0, C (N,W), clip (N,4))."""

    def __init__(self, root, frames, span):
        self.items = []
        for p in sorted(glob.glob(os.path.join(root, "*.pt"))):
            for it in torch.load(p):
                if it["vid"] in frames.videos and it["f0"] + span < frames.videos[it["vid"]]:
                    self.items.append(it)
        self.items.sort(key=lambda it: it["C"].shape[0])

    def sample(self, max_n, rng=random):
        ok = [it for it in self.items if it["C"].shape[0] <= max_n] or self.items[:1]
        return rng.choice(ok)
