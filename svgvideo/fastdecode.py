"""Greedy decoding for the painter with one CUDA-graph-captured step.

Same tokens as Decoder.sample(mem, 1, K, greedy_first=True), but every step has fixed shapes:
the key/value cache is attended in full with a position mask instead of sliced, the grammar
state is updated in place with torch.where instead of boolean indexing, and all Lmax steps run
(finished sequences only emit PAD) so there is no per-step host sync. The step is captured once
per (batch, K) and replayed.
"""
import torch
import torch.nn.functional as F
from svg_painter import grammar as G
from svg_painter.model import anchor_dist2


def q2c_dev(Q, colkind):
    """grammar.q2c with the column-kind table already on Q's device (no host copies, graph-safe)."""
    Qf = Q.float()
    kinds = colkind[Q[..., 0].long().clamp(0, G.N_TYPES - 1)]
    out = torch.zeros_like(Qf)
    out[..., 0] = Qf[..., 0]
    for k in (G.K_POS, G.K_SIZE, G.K_ANG, G.K_COL, G.K_ALPHA):
        out = torch.where(kinds == k, G._deq(k, Qf), out)
    return out


class FastGreedy:
    def __init__(self, dec, use_graph=True):
        self.dec, self.use_graph = dec, use_graph
        self.cache = {}

    def _alloc(self, mem, K):
        dec, c = self.dec, self.dec.c
        memory, pyr, gsrc = mem
        B, M, D = memory.shape
        dev, dt = memory.device, memory.dtype
        h, dh = c.heads, D // c.heads
        L = G.max_seq_len(K) - 1
        st = dict(
            memory=memory.clone(), pyr=[p.clone() for p in pyr], gsrc=[s.clone() for s in gsrc],
            cross=[b.cross.memory(memory).clone() for b in dec.blocks],
            ck=[torch.zeros(B, h, L, dh, device=dev, dtype=dt) for _ in dec.blocks],
            cv=[torch.zeros(B, h, L, dh, device=dev, dtype=dt) for _ in dec.blocks],
            Q=torch.zeros(B, K, G.W, dtype=torch.long, device=dev),
            n=torch.zeros(B, dtype=torch.long, device=dev), j=torch.zeros(B, dtype=torch.long, device=dev),
            t=torch.zeros(B, dtype=torch.long, device=dev), done=torch.zeros(B, dtype=torch.bool, device=dev),
            tok=torch.full((B,), G.BOS, dtype=torch.long, device=dev),
            slot=torch.full((B,), G.SLOT_BOS, dtype=torch.long, device=dev),
            pos=torch.zeros(1, dtype=torch.long, device=dev),
            B=B, K=K, L=L, D=D, ar=torch.arange(B, device=dev), arL=torch.arange(L, device=dev),
            len=G.TOK_LEN.to(dev), kind=G.TOK_KIND.to(dev), col=G.TOK_COL.to(dev),
            base=torch.tensor(G.KIND_BASE, device=dev), kmask=G.KIND_MASK.to(dev), colkind=G.COL_KIND.to(dev),
            typecols=(torch.arange(G.VOCAB, device=dev) >= G.TYPE0) & (torch.arange(G.VOCAB, device=dev) < G.TYPE0 + G.N_TYPES),
        )
        return st

    def _reset(self, st, mem):
        memory, pyr, gsrc = mem
        st["memory"].copy_(memory)
        for a, b in zip(st["pyr"], pyr):
            a.copy_(b)
        for a, b in zip(st["gsrc"], gsrc):
            a.copy_(b)
        for li, b in enumerate(self.dec.blocks):
            st["cross"][li].copy_(b.cross.memory(memory))
            st["ck"][li].zero_()
            st["cv"][li].zero_()
        for k in ("Q", "n", "j", "t", "pos"):
            st[k].zero_()
        st["done"].zero_()
        st["tok"].fill_(G.BOS)
        st["slot"].fill_(G.SLOT_BOS)

    def _step(self, st):
        dec, c = self.dec, self.dec.c
        B, K, D = st["B"], st["K"], st["D"]
        n, j, t, done, Q, ar = st["n"], st["j"], st["t"], st["done"], st["Q"], st["ar"]
        # next slot / element index / anchor (Stepper.next_*)
        s = 3 + t * (G.MAXTOK - 1) + (j - 1)
        s = torch.where(j == 0, torch.full_like(s, G.SLOT_START), s)
        nxt = torch.where(done, torch.full_like(s, G.SLOT_PAD), s)
        kidx = torch.where(done, torch.full_like(n, K), n).clamp(max=c.k_shapes)
        Cc = q2c_dev(Q[ar, n.clamp(max=K - 1)], st["colkind"])
        anc = (G.shape_anchors(Cc)[ar, j.clamp(max=G.MAXTOK - 1)] * (~done)[:, None]).reshape(B, 1, 4)
        x = dec.embed(st["tok"], st["slot"], nxt, kidx, st["pos"].expand(B))[:, None]
        mem = (st["memory"], st["pyr"], st["gsrc"])
        x = dec.look(x, mem, anc)
        d2 = anchor_dist2(anc, dec.g)
        seen = (st["arL"] <= st["pos"])[None, None, None, :]
        for li, b in enumerate(dec.blocks):
            q, k, v = b.attn.split(b.n1(x))
            st["ck"][li].index_copy_(2, st["pos"], k.to(st["ck"][li].dtype))
            st["cv"][li].index_copy_(2, st["pos"], v.to(st["cv"][li].dtype))
            y = F.scaled_dot_product_attention(q, st["ck"][li], st["cv"][li], attn_mask=seen)
            x = x + b.attn.o(y.transpose(1, 2).reshape(B, 1, D))
            x = x + b.cross(b.n2(x).reshape(B, 1, D), st["cross"][li], d2).reshape(B, 1, D)
            x = x + b.mlp(b.n3(x))
        logits = dec.logits(x[:, 0]).float()
        # grammar mask (Stepper.mask), without boolean index assignment
        kind = torch.where(j == 0, torch.full_like(j, G.K_START), st["kind"][t, j.clamp(max=G.MAXTOK - 1)])
        kind = torch.where(done, torch.full_like(kind, G.K_NONE), kind)
        m = st["kmask"][kind]
        no_more = (n >= K) & (j == 0) & ~done
        m = m & ~(no_more[:, None] & st["typecols"][None])
        new = logits.masked_fill(~m, float("-inf")).argmax(-1)
        new = torch.where(done, torch.full_like(new, G.PAD), new)
        # Stepper.push, in place
        live = ~done
        at_start = (j == 0) & live
        ended = at_start & (new == G.END)
        fresh = at_start & ~ended
        t_new = torch.where(fresh, new - G.TYPE0, t)
        jj = j.clamp(max=G.MAXTOK - 1)
        col = st["col"][t_new, jj]
        val = new - st["base"][st["kind"][t_new, jj]]
        nn_ = n.clamp(max=K - 1)
        Q[ar, nn_, col] = torch.where(live & ~at_start, val, Q[ar, nn_, col])
        Q[ar, nn_, 0] = torch.where(fresh, new - G.TYPE0, Q[ar, nn_, 0])
        j_new = torch.where(live & ~ended, j + 1, j)
        fin = live & (j_new >= st["len"][t_new]) & ~ended
        n.copy_(n + fin.long())
        j.copy_(torch.where(fin, torch.zeros_like(j_new), j_new))
        t.copy_(t_new)
        done.copy_(done | ended)
        st["tok"].copy_(new)
        st["slot"].copy_(nxt)
        st["pos"].add_(1)

    @torch.no_grad()
    def sample(self, mem, K):
        """Greedy decode of up to K shapes per image -> Q (B,K,W), n (B,)."""
        B = mem[0].shape[0]
        key = (B, K)
        dev = mem[0].device
        amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
        if key not in self.cache:
            with torch.autocast(**amp):
                st = self._alloc(mem, K)
            graph = None
            if self.use_graph and dev.type == "cuda":
                with torch.autocast(**amp):
                    self._reset(st, mem)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    for _ in range(3):
                        self._step(st)
                torch.cuda.current_stream().wait_stream(s)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    self._step(st)
            self.cache[key] = (st, graph)
        st, graph = self.cache[key]
        with torch.autocast(**amp):
            self._reset(st, mem)
        for _ in range(st["L"]):
            if graph is not None:
                graph.replay()
            else:
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    self._step(st)
        return st["Q"].clone(), st["n"].clone()
