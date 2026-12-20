import ctypes as ct
import os
import random
import sys
from pathlib import Path

import pandas as pd
import torch as t

from pqdsa.evaluation.data import LENGTHS, dataset
from pqdsa.methods.pq import codes
from pqdsa.methods.query import effective, native
from pqdsa.methods.scan import P, Scan, extend
from pqdsa.runtime import device
from pqdsa.weights import load_state, params

O = Path("results/e43")


def state(i, m):
    return load_state(i, int(m[1:]))


native_dispatch = ct.CDLL("build/pq.so").native_dispatch
native_dispatch.argtypes = [ct.c_int] * 5 + [P, ct.POINTER(P)]
checks = []


def pointers(args):
    return (P * len(args))(*[a.data_ptr() if a is not None else 0 for a in args])


@t.no_grad()
def bench(i, n, items, b, stats):
    q, w, k = [
        t.stack([v[key][-1] if key != "k" else v[key] for v in items[:b]]).contiguous().cuda()
        for key in ("q", "w", "k")
    ]
    assert all(v["pos"][-1] == n - 1 for v in items[:b])
    qf, wf = q.float(), w.float()
    stream = t.cuda.current_stream().cuda_stream
    graphs = {}
    keep = []
    rows = []
    new = k[:, -1].clone().contiguous()

    def capture(m):
        vals = t.empty(b, 2048, device=device)
        ids = t.empty(b, 2048, dtype=t.long, device=device)
        keep.extend([vals, ids])
        if m.startswith("native"):
            y = t.empty(b, n, device=device)
            dots = t.empty(b, 8, n, device=device)
            args = pointers([k, q, w, y, dots])
            keep.extend([y, dots])

            def encode():
                k[:, -1].copy_(new)

            def prepare():
                pass

            def scan():
                if m == "native_mm":
                    t.bmm(q, k.transpose(1, 2), out_dtype=t.float32, out=dots)
                assert not native_dispatch(int(m == "native_warp"), b, n, 8192, n // 8192, stream, args)

            scan()
            ref = t.stack(
                [
                    native(qf[j : j + 1], key.float(), wf[j : j + 1], t.tensor([n - 1], device=device))[
                        0
                    ]
                    for j, key in enumerate(k)
                ]
            )
        else:
            a = extend(state(i, m))
            z = t.stack([codes(key.float(), a).byte() for key in k])
            x = t.empty(b, 128, device=device)
            sc = Scan(x, a, z.clone(), (new, qf, wf, stats))
            keep.append(sc)
            y = sc.y
            sc.call(1)
            t.testing.assert_close(x, effective(qf, wf, "diag", {"stats": stats}), atol=3e-5, rtol=1e-4)
            ref = sc.score().clone()

            def encode():
                sc.call(0)

            def scan():
                sc.call(3)

            def prepare():
                sc.call(1)
                sc.prep()

            encode()
            prepare()
            scan()
            sc.verify(b)
            mismatch = (sc.z != z).sum().item()
            assert mismatch == 0, (i, n, b, m, mismatch)
        err = (ref - y).abs().max().item()
        t.testing.assert_close(y, ref, atol=0.002, rtol=2e-4)
        overlap = (
            t.zeros_like(y)
            .scatter_(1, ref.topk(2048).indices, 1.0)
            .gather(1, y.topk(2048).indices)
            .mean()
            .item()
        )
        checks.append(dict(layer=i, n=n, batch=b, method=m, error=err, agreement=overlap))

        def top():
            t.topk(y, 2048, dim=1, sorted=False, out=(vals, ids))

        def pre():
            encode()
            prepare()
            scan()

        def total():
            pre()
            top()

        def ready():
            encode()
            prepare()

        def eq():
            encode()
            sc.call(1)

        def proj():
            eq()
            t.mm(sc.x, sc.mat.T, out=sc.co)

        def stable():
            pre()
            t.argsort(y, dim=1, descending=True, stable=True)

        for name, f in [("encode", encode), ("pre", pre), ("total", total), ("stable", stable)] + (
            [] if m.startswith("native") else [("ready", ready), ("eq", eq), ("proj", proj)]
        ):
            for _ in range(4):
                f()
            g = t.cuda.CUDAGraph()
            g.capture_begin()
            f()
            g.capture_end()
            graphs[m, name] = g

    for m in ["g16", "g32", "native_mm", "native_warp"]:
        capture(m)
    start, end = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
    keys = list(graphs)
    rng = random.Random(37)
    flush = t.empty(192 * 1024 * 1024, device=device, dtype=t.uint8)
    for mode, repeat in [("cold", 1), ("warm", 8)]:
        for rep in range(25):
            rng.shuffle(keys)
            for m, label in keys:
                g = graphs[m, label]
                if mode == "warm":
                    g.replay()
                else:
                    flush.fill_(rep)
                start.record()
                for _ in range(repeat):
                    g.replay()
                end.record()
                end.synchronize()
                rows.append(
                    dict(
                        layer=i,
                        n=n,
                        batch=b,
                        method=m,
                        mode=mode,
                        stage=label,
                        rep=rep,
                        us=start.elapsed_time(end) * 1000 / repeat,
                    )
                )
    print(i, n, b)
    return pd.DataFrame(rows)


def main():
    t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    raw = []
    for i in map(int, sys.argv[1:]):
        items = {n: [] for n in LENGTHS}
        for task, j, n, v in dataset(i):
            items[n].append(v)
        stats = params(i)["stats"].contiguous()
        for n in LENGTHS:
            for b in [1, 8]:
                raw.append(bench(i, n, items[n], b, stats))
    df = pd.concat(raw)
    suf = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip().replace("/", "_")
    df.to_csv(O / f"timings{suf}.csv", index=False)
    pd.DataFrame(checks).to_csv(O / f"checks{suf}.csv", index=False)
    med = (
        df.groupby(["n", "batch", "mode", "method", "stage", "layer"])
        .us.median()
        .groupby(level=[0, 1, 2, 3, 4])
        .median()
        .unstack()
    )
    med.to_csv(O / f"latency{suf}.csv")
    print(med.loc[131072].round(3))


if __name__ == "__main__":
    with t.cuda.stream(t.cuda.Stream()):
        main()
