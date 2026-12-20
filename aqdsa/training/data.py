import json
from pathlib import Path

import numpy as np
import torch as t

from aqdsa.evaluation.data import read
from aqdsa.methods.query import effective, native
from aqdsa.runtime import device
from aqdsa.weights import params

src = Path("data/train16")


def records(split):
    return [r for r in json.loads((src / "manifest.json").read_text())["docs"] if r["split"] == split]


def capture(i, name):
    return read(src / f"{name}_{i}.pt")


def data(i, split):
    path = src / f"{split}{i}.npz"
    arr = np.load(path)["x"] if path.exists() else None
    if arr is None:
        assert split == "val"
        cal = params(i)
    rows = []
    for j, r in enumerate(records(split)):
        v = capture(i, r["name"])
        st = 8 if split == "val" else 1
        x = (
            t.tensor(arr[j], device=device)
            if arr is not None
            else effective(v["q"][::st].cuda().float(), v["w"][::st].cuda().float(), "diag", cal)
        )
        rows.append(
            (v["k"].cuda().float(), x, v["pos"][::st].cuda().long(), v["indices"][::st].cuda().long())
        )
    k, x, p, h = [t.stack(a) for a in zip(*rows)]
    truth = t.zeros((*p.shape, 16384), device=device, dtype=t.bool).scatter_(2, h, True)
    if split == "train":
        raw = [capture(i, r["name"]) for r in records(split)]
        return k, x, p, truth, *[t.stack([v[key] for v in raw]).cuda().float() for key in ("q", "w")]
    return k, x, p, truth


@t.no_grad()
def datasets(i):
    a = json.loads(Path("data/train32/manifest.json").read_text())
    cache = [read(f"data/train32/{j}_{i}.pt") for j in range(2)]
    p = params(i)
    rows = []
    for j, m in enumerate(a):
        train = j < 12
        assert m["split"] == ("train" if train else "val")
        v = cache[j % 2][m["sha"]]
        sl = slice(256, None, 1 if train else 8)
        k = v["k"].cuda().float()
        q, w = [v[key][sl].cuda().float() for key in ("q", "w")]
        pos = v["pos"][sl].cuda().long()
        assert pos.min() >= 24576
        x = effective(q, w, "diag", p)
        idx = t.cat(
            [
                native(qq, k, ww, pp).topk(2048).indices
                for qq, ww, pp in zip(q.split(64), w.split(64), pos.split(64))
            ]
        )
        truth = t.zeros(len(q), len(k), device=device, dtype=t.bool).scatter_(1, idx, True)
        rows.append((k, x, pos, truth, q, w))
    ds = data(i, "train")
    long = tuple(t.stack(z) for z in zip(*rows[:12]))
    ds = tuple(
        t.cat(
            [t.nn.functional.pad(d, (0, 0, 0, 16384) if j == 0 else (0, 16384)) if j in (0, 3) else d, l]
        )
        for j, (d, l) in enumerate(zip(ds, long))
    )
    return ds, (data(i, "val"), tuple(t.stack(z) for z in list(zip(*rows[12:]))[:4]))


TRAIN_LONG = Path("data/train_long")


@t.no_grad()
def training_data(i):
    (k, x, pos, h, q, w), old = datasets(i)
    train = [
        (k[j, :n], x[j], pos[j], h[j, :, :n], q[j], w[j])
        for j in range(36)
        for n in [16384 if j < 24 else 32768]
    ]
    val = [list(zip(*part)) for part in old]
    p = params(i)
    cache = [read(TRAIN_LONG / f"cap{j}_{i}.pt") for j in range(2)]
    for a, n in enumerate((65536, 131072)):
        val.append([])
        for j in range(4):
            r = cache[j % 2][j // 2]
            sl = slice(a * 256, (a + 1) * 256, 8 if j == 3 else 1)
            key = r["k"][:n].cuda().float()
            qq = r["q"][sl].cuda().float()
            ww = r["w"][sl].cuda().float()
            pp = r["pos"][sl].cuda().long()
            assert pp.min() == n - 8192 and pp.max() < n
            xx = effective(qq, ww, "diag", p)
            idx = t.cat(
                [
                    native(u, key, v, po).topk(2048).indices
                    for u, v, po in zip(qq.split(32), ww.split(32), pp.split(32))
                ]
            )
            truth = t.zeros(len(qq), n, device=device, dtype=t.bool).scatter_(1, idx, True)
            if j == 3:
                val[-1].append((key, xx, pp, truth))
            else:
                train.append((key, xx, pp, truth, qq, ww))
    lengths = t.tensor([len(a[0]) for a in train], device=device)
    arrays = [
        t.cat(parts) if j == 0 else t.cat([p.flatten() for p in parts]) if j == 3 else t.stack(parts)
        for j, parts in enumerate(zip(*train))
    ]
    return (*arrays, lengths, lengths.cumsum(0) - lengths), val
