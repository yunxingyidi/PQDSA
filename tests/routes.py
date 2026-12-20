"""Regression tests on real captures for bank layouts, ties, prefill and decode."""

import torch as t

from pqdsa.evaluation.data import examples
from pqdsa.methods.blocks import BLOCK_SIZES, Blocks
from pqdsa.methods.pq import codes
from pqdsa.methods.scan import Scan
from pqdsa.methods.topk import retrieve
from pqdsa.weights import load_state
from bench.longbench.direct import Direct


@t.no_grad()
def main():
    row = next(v for _, _, n, v in examples(0) if n == 16384)
    keys = row["k"].float().cuda()
    for g in (16, 32):
        state = load_state(0, g)
        for size in BLOCK_SIZES:
            layout = Blocks(size)
            # Replicate bank zero only to isolate layout/index arithmetic, not to measure recall.
            single = tuple(v[:1].expand(layout.banks, *v.shape[1:]) for v in state)
            a = layout.for_length(single, len(keys))
            z = codes(keys, a, layout)
            x = row["q"][:4, 0].cuda().float().contiguous()
            x[0].zero_()
            pos = t.tensor([8192, 2047, 4096, 16383], device="cuda")
            scan = Scan(x, a, z)
            ref = retrieve(scan, pos)
            scan.verify(4)
            assert t.equal(ref[0], t.arange(2048, device="cuda"))
            for mode in ("threshold", "progressive"):
                out = retrieve(scan, pos, mode, 15)
                assert t.equal(out.sort(1).values, ref.sort(1).values), (g, size, mode)
    routes = [Direct(0, topk=m) for m in ("stable", "threshold", "progressive")]
    # Cross a bank boundary with a single appended Key. No padding in the real attention mask.
    for g in (16, 32):
        for route in routes:
            route.mode = "linear_direct"
            route.b = route.books[str(g)]
        for n, pre in [(8192, True), (8193, False)]:
            q = row["q"][: 256 if pre else 1].cuda()[None]
            w = row["w"][: q.size(1)].cuda()[None]
            if pre:
                # Supply the final 256 real queries as the last chunk of a prefill.
                q = q.repeat(1, 32, 1, 1)
                w = w.repeat(1, 32, 1)
                for route in routes:
                    route(0, 1, q, keys[None, :n], w, None, None, None)
            start = q.size(1) - min(256, q.size(1))
            pos = t.arange(n - q.size(1) + start, n, device="cuda")
            valid = (t.arange(n, device="cuda") <= pos[:, None])[None]
            out = [
                r(start, q.size(1), q, keys[None, :n], w, valid, None, None).sort(-1).values
                for r in routes
            ]
            assert all(t.equal(v, out[0]) for v in out[1:]), (g, n)
    print("All layouts, boundary ties, causal prefill and decode passed.")


if __name__ == "__main__":
    main()
