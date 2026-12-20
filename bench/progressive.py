import os
import random
import sys
from pathlib import Path

import pandas as pd
import torch as t

from aqdsa.evaluation.data import dataset
from aqdsa.methods.pq import codes
from aqdsa.methods.scan import Scan, extend
from aqdsa.runtime import device
from aqdsa.weights import params
from bench.baseline import checks, state

out45 = Path("results/e45")
from aqdsa.methods.topk import ThresholdSelector


@t.no_grad()
def test(i, n, b, items, stats, g):
    q, w, k = [
        t.stack([v[key][-1] if key != "k" else v[key] for v in items[:b]]).contiguous().cuda()
        for key in ("q", "w", "k")
    ]
    assert all(v["pos"][-1] == n - 1 for v in items[:b])
    a = extend(state(i, f"g{g}"))
    z = t.stack([codes(key.float(), a).byte() for key in k])
    sc = Scan(
        t.empty(b, 128, device=device),
        a,
        z.clone(),
        (k[:, -1].contiguous(), q.float(), w.float(), stats),
    )

    selector = ThresholdSelector(sc, i % 16)
    cnt, tau, ids = selector.count, selector.threshold, selector.ids
    op = selector.call

    def prep():
        sc.call(0)
        sc.call(1)
        sc.prep()

    prep()
    sc.call(3)
    assert t.equal(z, sc.z)
    ref = sc.y.clone()
    expected = ref.argsort(dim=1, descending=True, stable=True)[:, :2048].sort(1).values
    val = ref.new_empty(b, 2048)
    ix = t.empty_like(expected)

    def top():
        t.topk(sc.y, 2048, sorted=False, out=(val, ix))

    top()
    diff = (ix.sort(1).values != expected).any(1).sum().item()

    def verify():
        assert t.equal(ids.long().sort(1).values, expected), (i, n, b, g, cnt, ids)

    for j in (2, 3):
        op(0)
        op(1)
        assert t.equal(tau, ref[:, i % 16 :: 16].topk(160).values[:, -1])
        op(j)
        assert t.equal(cnt, (ref >= tau[:, None]).sum(1)), cnt
        op(4)
        op(5)
        verify()
    checks.append(
        dict(
            layer=i,
            n=n,
            batch=b,
            g=g,
            retained=cnt.float().mean().item(),
            fallback=(cnt < 2048).sum().item(),
            torch_tie_diff=diff,
        )
    )
    cnt.zero_()
    op(4)
    op(5)
    verify()
    graphs = {}
    for name, seq in dict(
        prep=[],
        full_scan=[sc.call],
        full=[sc.call, top],
        sample=[0, 1],
        high_scan=[0, 1, 2, 4],
        control_scan=[0, 1, 3, 4],
        high=[0, 1, 2, 4, 5],
        control=[0, 1, 3, 4, 5],
    ).items():

        def f():
            prep()
            for fn in seq:
                if isinstance(fn, int):
                    op(fn)
                elif fn == top:
                    top()
                else:
                    sc.call(3)

        for _ in range(3):
            f()
        graph = t.cuda.CUDAGraph()
        graph.capture_begin()
        f()
        graph.capture_end()
        graphs[name] = graph
        if name in ("high", "control"):
            graph.replay()
            verify()
    start, end = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
    flush = t.empty(192 * 1024 * 1024, device=device, dtype=t.uint8)
    keys = list(graphs)
    rng = random.Random(37)
    rows = []
    for mode, repeat in [("cold", 1), ("warm", 8)]:
        for rep in range(25):
            rng.shuffle(keys)
            for label in keys:
                graph = graphs[label]
                if mode == "warm":
                    graph.replay()
                else:
                    flush.fill_(rep)
                start.record()
                for _ in range(repeat):
                    graph.replay()
                end.record()
                end.synchronize()
                rows.append(
                    dict(
                        layer=i,
                        n=n,
                        batch=b,
                        g=g,
                        mode=mode,
                        stage=label,
                        rep=rep,
                        us=start.elapsed_time(end) * 1000 / repeat,
                    )
                )
    df = pd.DataFrame(rows)
    print(
        i, n, b, g, df.query("mode=='cold'").groupby("stage").us.median().round(2).to_dict(), flush=True
    )
    return df


def main():
    print(t.cuda.get_device_name(), os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip())
    t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    for i in map(int, sys.argv[1:]):
        items = {n: [] for n in [131072, 65536, 262144]}
        for task, j, n, v in dataset(i):
            if n in items:
                items[n].append(v)
        stats = params(i)["stats"].contiguous()
        raw = [test(i, n, b, items[n], stats, g) for n in items for b in (1, 8) for g in (16, 32)]
        pd.concat(raw).to_csv(out45 / f"time{i}.csv", index=False)
        pd.DataFrame(checks).query("layer==@i").to_csv(out45 / f"check{i}.csv", index=False)


if __name__ == "__main__":
    with t.cuda.stream(t.cuda.Stream()):
        main()
