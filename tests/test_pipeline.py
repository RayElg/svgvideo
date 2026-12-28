"""The whole tracker on a few synthetic frames: runs, keeps ids stable, and writes valid SVG.
Needs the weights in weights/.   python -m tests.test_pipeline"""
import xml.etree.ElementTree as ET
import torch
from svgvideo.pipeline import Tracker, Settings
from svgvideo.video import to_svg, psnr

torch.manual_seed(0)
ys, xs = torch.meshgrid(torch.arange(512.0), torch.arange(512.0), indexing="ij")
frames = []
for f in range(3):  # a disc moving right over a gradient background
    bg = torch.stack([xs / 512, ys / 512, torch.full_like(xs, 0.5)])
    disc = ((xs - 180 - 12 * f) ** 2 + (ys - 256) ** 2 < 70 ** 2).float()
    frames.append(bg * (1 - disc) + torch.tensor([0.9, 0.2, 0.1])[:, None, None] * disc)

tr = Tracker.from_weights("weights", "cpu", Settings(plan="1:32"))
tr.start(frames[0])
first = set(tr.ids.tolist())
for f in frames[1:]:
    tr.step(f)
    print(f"{psnr(tr.render(), f):.2f} dB, {tr.C.shape[0]} shapes, {tr.last}")
assert tr.C.shape[0] > 0 and torch.isfinite(tr.C).all()
assert len(first & set(tr.ids.tolist())) > 0, "no shape survived two frames"
ET.fromstring(to_svg(tr.C, tr.clip))
print("OK")
