"""The full tracker: the painter paints the first frame, then every frame

  1. FlowLite estimates the flow from the previous frame,
  2. each shape is moved by the affine motion fitted to the flow under it,
  3. ShapeStep corrects every shape in a few passes,
  4. CreateHead adds new shapes where the render still misses the frame (in rounds),
  5. the keep rule drops shapes that no longer help and caps the count.
"""
import os
from dataclasses import dataclass, asdict
import torch
import torch.nn.functional as F
from svg_painter import grammar as G
from .create import load_create, propose, disocclusion
from .flownet import load_flowlite
from .net import ShapeStep
from .tiles import render, removal_cost
from .track import net_step, flows
from .video import shapes_from_paint

S = G.S
WEIGHTS = dict(painter="painter.pt", heads="heads.pt", flow="flowlite.pt", step="shapestep.pt", create="createhead.pt")


@dataclass
class Settings:
    plan: str = "1:256,2:128,4:64,8:16"  # painter plan for the first frame: zoom:shapes per tile (2,816 shapes)
    passes: int = 3            # ShapeStep passes per frame
    rounds: int = 2            # creation rounds per frame
    create_max: int = 128      # most new shapes in the first round
    create_max2: int = 64      # most new shapes in later rounds
    create_thresh: float = 0.0 # a candidate is created only if its existence logit exceeds this
    keep: str = "cost"         # "cost": exact removal cost; "vis": visible area
    keep_decay: float = 0.8    # cost rule: a shape's score is max(cost, decay * last score)
    keep_min: float = 0.05     # cost rule: drop shapes scoring below this
    create_min: float = -1e9   # cost rule: a new shape must reduce the error by this much to stay
    min_vis: float = 2.0       # vis rule: drop shapes with fewer visible pixels
    cap: float = 1.5           # at most cap x the first frame's shape count


def load_shapestep(path, device):
    ck = torch.load(path, map_location=device)
    net = ShapeStep(**ck["cfg"]).to(device).eval()
    net.load_state_dict(ck["net"])
    return net


class Tracker:
    """Tracks one clip: call start() on frame 0, then step() on each next frame.
    State is in .C (N,W), .clip (N,4) [x0,y0,x1,y1], and .ids (N,)."""

    def __init__(self, step, create, flow, device, settings=None, painter=None, heads=None):
        self.net, self.head, self.flow = step, create, flow
        self.painter, self.heads = painter, heads
        self.head_kind = "grad"   # offset head used when painting; "edge" for heads rebuilt from the browser export
        self.dev = torch.device(device)
        self.s = settings or Settings()

    @classmethod
    def from_weights(cls, folder, device="cuda", settings=None, painter=True):
        """Load every network from a folder holding the files named in WEIGHTS."""
        p = {k: os.path.join(folder, v) for k, v in WEIGHTS.items()}
        pm = hd = None
        if painter:
            from svg_painter.model import load_model
            from svg_painter.offset import load_heads
            pm = load_model(p["painter"], device)[0].eval()
            hd = load_heads(p["heads"], device)
        tr = cls(load_shapestep(p["step"], device), load_create(p["create"], device), load_flowlite(p["flow"], device),
                 device, settings, pm, hd)
        if painter and torch.load(p["heads"], map_location="cpu").get("edge_only"):
            tr.head_kind = "edge"
        return tr

    @torch.no_grad()
    def paint(self, frame):
        """Paint one frame (3,512,512) from scratch with the painter -> shapes, clips."""
        from svg_painter.paint import parse_plan
        plan = parse_plan(self.s.plan)
        if self.dev.type == "cuda":
            from .fastpaint import paint_fast
            from .fastdecode import FastGreedy
            out = paint_fast(self.painter, frame[None], plan, self.heads, self.head_kind, decoder=FastGreedy(self.painter.dec))
        else:
            from svg_painter.paint import paint
            out = paint(self.painter, frame[None], plan, self.heads, self.head_kind)
        return shapes_from_paint(out, 0)

    def start(self, frame, C=None, clip=None):
        """frame (3,512,512) in [0,1]. Without shapes, the painter paints it."""
        frame = frame.to(self.dev)
        if C is None:
            C, clip = self.paint(frame)
        self.C, self.clip = C.to(self.dev).float(), clip.to(self.dev).float()
        self.ids = torch.arange(self.C.shape[0], device=self.dev)
        self.next_id = self.C.shape[0]
        self.max_n = int(self.s.cap * self.C.shape[0])
        self.prev, self.score = frame, None
        self.last = dict(new=0, gone=0)
        return self

    @torch.no_grad()
    def step(self, frame):
        s, dev = self.s, self.dev
        cur, prev = frame.to(dev), self.prev
        flow = flows(self.flow, None, prev[None], cur[None])
        C, cl = net_step(self.net, self.C, self.clip, prev, cur, flow[0], s.passes)
        ids, gone = self.ids, 0
        if s.keep == "vis":
            keep = render(C, cl, S, want_vis=True)["vis"] >= s.min_vis
            gone = int((~keep).sum())
            C, cl, ids = C[keep], cl[keep], ids[keep]

        cur256 = F.interpolate(cur[None], size=(256, 256), mode="area")
        occ = None
        if self.head.occ:
            back = flows(self.flow, None, cur[None], prev[None])
            occ = disocclusion(F.interpolate(flow, size=(256, 256), mode="area") / 2, F.interpolate(back, size=(256, 256), mode="area") / 2)
        R = render(C, cl, 256)["canvas"][None]
        new = propose(self.head, cur256, R, s.create_max, s.create_thresh, occ, s.rounds, s.create_max2)[0]

        n_old = C.shape[0]
        C = torch.cat([C, new])
        cl = torch.cat([cl, torch.tensor([0.0, 0.0, S, S], device=dev).expand(new.shape[0], 4)])
        ids = torch.cat([ids, torch.arange(self.next_id, self.next_id + new.shape[0], device=dev)])
        self.next_id += new.shape[0]
        if s.keep == "cost":
            cost = removal_cost(C, cl, cur256[0], 256)[0]
            sc = cost.clone()
            if self.score is not None and s.keep_decay > 0:
                sc[:n_old] = torch.maximum(cost[:n_old], s.keep_decay * self.score)
            keep = sc >= s.keep_min
            keep[n_old:] &= cost[n_old:] >= s.create_min
            if int(keep.sum()) > self.max_n:
                keep = torch.zeros_like(keep).scatter(0, torch.where(keep, sc, torch.full_like(sc, -1e30)).topk(self.max_n).indices, True)
            self.score = sc[keep]
        else:
            keep = torch.ones(C.shape[0], dtype=torch.bool, device=dev)
            if C.shape[0] > self.max_n:
                vis = render(C, cl, S, want_vis=True)["vis"]
                keep = torch.zeros_like(keep).scatter(0, vis.topk(self.max_n).indices, True)
        gone += int((~keep[:n_old]).sum())
        self.C, self.clip, self.ids = C[keep], cl[keep], ids[keep]
        self.prev = cur
        self.last = dict(new=int(new.shape[0]), gone=gone)
        return self

    def render(self, res=S):
        return render(self.C, self.clip, res)["canvas"]

    def settings(self):
        return asdict(self.s)
