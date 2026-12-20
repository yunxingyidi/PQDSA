import torch as t

import bench.longbench.stage as stage
from pqdsa.methods.pq import encode_block
from pqdsa.methods.query import effective
from pqdsa.methods.scan import Scan
from pqdsa.methods.topk import retrieve, stable_indices
from pqdsa.weights import load_state, params
from bench.longbench import config


class Direct:
    def __init__(self, i, layout=config.layout, trained=config.trained, topk=config.topk):
        self.topk = topk
        self.width = min(layout.size or 32768, 32768)
        self.capacity = ((24576 + self.width - 1) // self.width) * self.width
        count = self.capacity // self.width
        self.stats = params(i)
        self.i = i
        self.books = {}
        self.learned = {}
        self.checked = set()
        for g in (16, 32):
            a = tuple(x[:count].clone() for x in load_state(i, g, layout.weights(i, g, trained)))
            assert a[1].shape == (count, g, 256, 128 // g)
            self.books[str(g)] = dict(state=a, g=g, decoded=None)

    def __call__(self, start, end, iq, ik, iw, valid, scores, indices, *, stop_after=None):
        if self.mode == "native":
            return indices
        assert self.mode == "linear_direct"
        k = ik[0]
        n = len(k)
        g = self.b["g"]
        a = self.b["state"]
        width = self.width
        nb = (n + width - 1) // width
        pre = iq.size(1) > 1
        if start == 0:
            if pre:
                self.z = t.zeros(self.capacity, g, device="cuda", dtype=t.uint8)
            else:
                assert self.z.shape == (self.capacity, g)
            for j in range(0 if pre else nb - 1, nb):
                l = j * width if pre else n - 1
                h = min((j + 1) * width, n)
                z = encode_block(k[l:h], a[0][j], a[1][j])
                self.z[l:h].copy_(z)
        if stop_after == "enc":
            return self.z
        if n <= 2048 or (pre and end <= 2048):
            return indices
        if start % 256 == 0:
            q, w = iq[0, start : start + 256].float(), iw[0, start : start + 256].float()
            x = effective(q, w, "diag", self.stats).contiguous()
            if stop_after == "eq":
                return x
            sc = Scan(x, a, self.z[: nb * width].view(nb, width, g))
            if stop_after == "setup":
                return sc
            if self.topk != "stable":
                # E42 runs unpadded causal prefill or a single appended token.
                first = n - iq.size(1) + start
                positions = t.arange(first, first + len(x), device=x.device)
                self.buf = retrieve(sc, positions, self.topk, self.i % 16)
            else:
                self.buf = sc.score()[:, :n]
            if (g, pre) not in self.checked:
                if self.topk != "stable":
                    scores = sc.score()
                    ref = stable_indices(
                        scores, t.arange(scores.shape[1], device=x.device) <= positions[:, None]
                    )
                    assert t.equal(self.buf.sort(1).values, ref.sort(1).values)
                sc.verify(1)
                self.checked.add((g, pre))
        y = self.buf[start % 256 : start % 256 + end - start]
        if stop_after == "pre":
            return y
        if self.topk != "stable":
            return y[None]
        assert y.shape == valid[0].shape
        return stable_indices(y, valid[0])[None]


class Stage(stage.Stage):
    def step(self, ring, requests, inputs, trace):
        if requests[0][3] == 1 and not self.flushed:
            t.cuda.empty_cache()
            self.flushed = True
        return super().step(ring, requests, inputs, trace)

    def reset(self):
        super().reset()
        self.flushed = False
        t.cuda.empty_cache()


def serve(rank, conn, shared):
    stage.Stage = Stage
    stage.serve(rank, conn, shared)
