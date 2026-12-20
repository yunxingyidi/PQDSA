"""Decode after KV append, same code as E42. Median of synchronized sequences."""

import random
import time
from pathlib import Path

import pandas as pd
import torch as t

from aqdsa.evaluation.data import examples
from aqdsa.methods.pq import codes
from bench.longbench.direct import Direct

O = Path("results/e43")


def native(q, k, w, valid, last):
    scores = t.einsum("bqhd,bkd->bqhk", q.float(), k.float()).relu_()
    scores = (scores * w.float().unsqueeze(-1)).sum(2)
    scores.masked_fill_(~valid, -t.inf)
    if not last:
        return scores
    return scores.topk(2048, dim=-1).indices


@t.inference_mode()
def run():
    rows = []
    for i in [0, 6, 13, 20, 26]:
        d = Direct(i)
        d.mode = "linear_direct"
        v = next(v for task, j, n, v in examples(i) if n == 16384)
        q, k, w = [v[key].cuda().bfloat16()[None] for key in ("q", "k", "w")]
        q = q[:, -1:]
        w = w[:, -1:]
        assert k.size(1) == 16384 and v["pos"][-1] == 16383
        valid = t.ones(1, 1, 16384, device="cuda", dtype=t.bool)
        args = (0, 1, q, k, w, valid, None, None)
        for m in ("native", "16", "32"):
            if m == "native":
                fs = {
                    "pre": lambda: native(q, k, w, valid, False),
                    "total": lambda: native(q, k, w, valid, True),
                }
            else:
                d.b = d.books[m]
                d.z = t.zeros(24576, int(m), device="cuda", dtype=t.uint8)
                d.z[:16384] = codes(k[0].float(), d.b["state"]).reshape(16384, -1)
                ref = d(*args)
                fs = {
                    a: (lambda label=a: d(*args, stop_after=label))
                    for a in ("enc", "eq", "setup", "pre")
                }
                fs["total"] = lambda: d(*args)
                assert t.equal(ref, fs["total"]())
            for f in fs.values():
                for _ in range(5):
                    f()
            keys = list(fs)
            for j in range(21):
                random.Random(42 + j).shuffle(keys)
                for label in keys:
                    f = fs[label]
                    t.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(32):
                        f()
                    t.cuda.synchronize()
                    rows.append((i, m, label, j, (time.perf_counter() - start) * 1e6 / 32))
        print("live", i, flush=True)
    df = pd.DataFrame(rows, columns=["layer", "method", "stage", "rep", "us"])
    df.to_csv(O / "live.csv", index=False)
    print(df.groupby(["method", "stage", "layer"]).us.median().groupby(level=[0, 1]).median().unstack())


if __name__ == "__main__":
    run()
