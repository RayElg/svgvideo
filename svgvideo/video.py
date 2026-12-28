"""Reading frames, scoring, and writing shapes out as SVG or outline images."""
import colorsys
import glob
import os
import numpy as np
import torch
from PIL import Image, ImageDraw
from svg_painter import grammar as G

S = G.S
EVAL_CLIPS = "bear,blackswan,car-shadow,dance-twirl,dog,horsejump-high,parkour,soapbox"


def square(im, size=S):
    """Centre square crop of a PIL image, resized to size x size."""
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.LANCZOS)


def to_tensor(im):
    return torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1).float() / 255


def load_frames(path, frames=None, stride=1):
    """A folder of images, or a video file (needs imageio[ffmpeg]) -> (F,3,512,512) in [0,1]."""
    if os.path.isdir(path):
        files = sorted(f for f in glob.glob(os.path.join(path, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        files = files[::stride][:frames]
        return torch.stack([to_tensor(square(Image.open(f))) for f in files])
    import imageio.v3 as iio
    out = []
    for i, fr in enumerate(iio.imiter(path)):
        if i % stride:
            continue
        out.append(to_tensor(square(Image.fromarray(fr))))
        if frames and len(out) == frames:
            break
    return torch.stack(out)


def load_davis(root, name, frames=None, stride=1):
    """One DAVIS clip (root is the folder holding JPEGImages/480p)."""
    return load_frames(os.path.join(root, "JPEGImages", "480p", name), frames, stride)


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean().clamp(min=1e-10)))


def shapes_from_paint(out, b=0):
    """Painter output (svg_painter.paint.paint) -> shapes (N,W) and clip rectangles (N,4) as x0,y0,x1,y1."""
    keep = out["keep"][b]
    C = out["C"][b][keep].float()
    if "clip" in out:
        return C, out["clip"][b][keep].float()
    t = torch.tensor(out["tiles"], dtype=torch.float32, device=C.device)[out["tile"].to(keep.device)[keep]]
    return C, torch.stack([t[:, 0], t[:, 1], t[:, 0] + t[:, 2], t[:, 1] + t[:, 3]], 1)


def to_svg(C, clip, size=S):
    """Shapes and their clip rectangles -> SVG document. Shapes whose clip covers the canvas are unclipped."""
    C, clip = C.detach().float().cpu(), clip.detach().float().cpu()
    full = (clip[:, 0] <= 0) & (clip[:, 1] <= 0) & (clip[:, 2] >= S) & (clip[:, 3] >= S)
    rects: list = [None]
    tile = []
    index = {}
    for c, f in zip(clip.tolist(), full.tolist()):
        if f:
            tile.append(0)
            continue
        key = tuple(round(v, 2) for v in c)
        if key not in index:
            index[key] = len(rects)
            rects.append((key[0], key[1], round(key[2] - key[0], 2), round(key[3] - key[1], 2)))
        tile.append(index[key])
    return G.to_svg(C, tile, rects, size)


def draw_outlines(img, C, ids):
    """The render faded toward white, with each shape's outline in a colour fixed by its identity."""
    base = (0.55 * img + 0.45).clamp(0, 1)
    im = Image.fromarray((base * 255).byte().permute(1, 2, 0).cpu().numpy())
    dr = ImageDraw.Draw(im)
    ts = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    for c, i in zip(C.detach().float().cpu().numpy(), ids.cpu().numpy()):
        col = tuple(int(255 * v) for v in colorsys.hsv_to_rgb((int(i) * 0.61803) % 1.0, 0.85, 0.8))
        t, g = int(c[0]), c[1:G.CR]
        if t in (G.T_ELL, G.T_RECT):
            cx, cy, rx, ry, an = g[:5]
            ca, sa = np.cos(an), np.sin(an)
            if t == G.T_ELL:
                lx, ly = rx * np.cos(ts), ry * np.sin(ts)
            else:
                lx, ly = np.array([-rx, rx, rx, -rx]), np.array([-ry, -ry, ry, ry])
            pts = [(float(x), float(y)) for x, y in zip(cx + lx * ca - ly * sa, cy + lx * sa + ly * ca)]
        elif t == G.T_CURVE:
            u = np.linspace(0, 1, 16)[:, None]
            P = g[:6].reshape(3, 2)
            q = (1 - u) ** 2 * P[0] + 2 * u * (1 - u) * P[1] + u ** 2 * P[2]
            dr.line([(float(x), float(y)) for x, y in q], fill=col, width=max(1, int(round(float(g[6])))))
            continue
        else:
            n = 3 if t == G.T_TRI else 4
            pts = [(float(x), float(y)) for x, y in g[:2 * n].reshape(n, 2)]
        dr.polygon(pts, outline=col, width=2)
    return to_tensor(im).to(img.device)


def save_image(img, path, quality=92):
    Image.fromarray((img.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()).save(path, quality=quality)


def survival(alive, gap=10):
    """alive: per-frame tensors of shape ids. Share of shapes (and of shapes born after frame 0) still
    present `gap` frames later, and births per frame."""
    sets = [set(x.tolist()) for x in alive]
    born = {}
    for f, st in enumerate(sets):
        for i in st:
            born.setdefault(i, f)
    n = len(sets)
    s_all = [len(sets[f] & sets[f + gap]) / max(1, len(sets[f])) for f in range(n - gap)]
    s_new = []
    for f in range(1, n - gap):
        nb = [i for i in sets[f] if born[i] == f]
        if nb:
            s_new.append(sum(i in sets[f + gap] for i in nb) / len(nb))
    births = sum(1 for f in born.values() if f > 0) / max(1, n - 1)
    return dict(surv10=float(np.mean(s_all)) if s_all else 1.0, new_surv10=float(np.mean(s_new)) if s_new else 0.0, births=births)
