import pandas as pd
import torch as t

from aqdsa.methods.binary import bits, score_codes, score_samples
from aqdsa.methods.pq import codes, training_features
from aqdsa.runtime import device
from aqdsa.training.data import training_data
from aqdsa.training.initialize import initialize
from aqdsa.training.loss import routing_loss
from aqdsa.training.sampling import LENS, samples


def expand(v, n):
    return v.expand(n, *v.shape[1:]) if len(v) == 1 else v[:n]


def predict(row, state, layout):
    k, x, pos, h = row
    z = codes(k, state, layout)
    y = score_codes(x, z, state[2], state[3])
    idx = y.masked_fill_(t.arange(len(k), device=device) > pos[:, None], -t.inf).argsort(
        dim=1, descending=True, stable=True
    )[:, :2048]
    return h.gather(1, idx).float().mean(1)


def fit(i, g, layout):
    O = layout.train_dir(g)
    O.mkdir(parents=True, exist_ok=True)
    if (O / f"best_{i}.pt").exists():
        return
    ds, val = training_data(i)
    start = initialize(i, g, ds, layout)
    steps = 5760 if g == 16 else 480
    tr, c, d, b0 = start
    k, x, pos, truth, q, w, lengths, offsets = ds
    rms = c.std((2, 3), keepdim=True)
    norm = d.std(2, keepdim=True)

    def delta(v):
        return t.nn.Parameter(t.zeros_like(v))

    dc = delta(c)
    dt = delta(tr)
    dd = delta(d)
    db = delta(b0)
    rate = 0.0004
    rank = 0.04
    groups = [
        dict(params=[v], lr=t.tensor(lr, device=device))
        for v, lr in zip((dd, dc, dt, db), (rate, 2 * rate, rate, rate))
    ]
    opt = t.optim.Adam(groups, capturable=True, fused=True)

    def state():
        change = dd * norm
        values = (tr + dt * 0.09, c + dc * rms, d + change, b0 + db - change.sum(1) * 0.5)
        return tuple(expand(v, layout.banks) for v in values)

    batch, sizeK = 16, 768
    # Preserve the first 480 batches from E40, then draw fresh independent stratified batches.
    plans = [samples(i + 100 * j, 480) for j in range(18 if g == 16 else 1)]
    inputs = [t.cat(parts) for parts in zip(*plans)]
    del plans
    buf = inputs[0][0].clone()

    def step(n):
        opt.zero_grad(set_to_none=True)
        doc = buf[:, :1]
        qids = buf[:, 1 : 1 + batch]
        ids = buf[:, 1 + batch : 1 + batch + sizeK]
        xx = x[doc, qids]
        pp = pos[doc, qids]
        labels = (
            truth[
                (offsets[doc] * 256)[:, :, None]
                + qids[:, :, None] * lengths[doc][:, :, None]
                + ids[:, None]
            ]
            .float()
            .reshape(-1, sizeK)
        )
        valid = (ids[:, None] <= pp[:, :, None]).reshape(-1, sizeK)
        keys = k[offsets[doc] + ids]
        u, cc, basis, beta = state()
        blocks = layout.count(n)
        feat = training_features(keys, u, cc, rms, blocks, bits)
        y = score_samples(xx, feat, basis, beta, blocks)
        native = (
            t.bmm(q[doc, qids].view(-1, batch * 8, 128), keys.transpose(1, 2)).relu().view(-1, 8, sizeK)
            * w[doc, qids].view(-1, 8, 1)
        ).sum(1)

        loss = routing_loss(y, native, valid, labels, rank)
        loss.backward()
        opt.step()
        return loss

    logs = []

    @t.no_grad()
    def measure(s):
        b = state()
        values = [t.cat([predict(row, b, layout) for row in part]).mean().item() for part in val]
        avg = sum(values[1:]) / 3
        logs.append(
            dict(
                layer=i,
                method=f"{g}x1",
                g=g,
                step=s,
                avg=avg,
                **dict(zip(["r16", "r32", "r64", "r128"], values)),
            )
        )
        return avg, b

    best, chosen = measure(0)
    at = 0
    graphs = []
    losses = []
    for a, n in enumerate(LENS):
        buf.copy_(inputs[a][0])
        step(n)
    assert dc.grad.norm() > 0 and dt.grad.norm() > 0
    assert dd.grad.norm() > 0
    assert db.grad.norm() > 0
    for a, n in enumerate(LENS):
        buf.copy_(inputs[a][1])
        graph = t.cuda.CUDAGraph()
        t.cuda.synchronize()
        graph.capture_begin()
        losses.append(step(n))
        graph.capture_end()
        graphs.append(graph)

    def save(label, values):
        path = O / f"{label}_{i}.pt"
        tmp = path.with_suffix(".tmp")
        t.save(
            dict(zip(["transform", "centers", "basis", "bias"], [z.detach().cpu() for z in values])), tmp
        )
        tmp.replace(path)

    stop = steps
    for j in range(4, 8640 if g == 16 else 480):
        if j in ((3600, 5040) if g == 16 else (300, 420)):
            for group in opt.param_groups:
                group["lr"].mul_(0.35)
        a = j % 4
        buf.copy_(inputs[a][j // 4])
        graphs[a].replay()
        if (
            j + 1 in (24, 80, 160, 320, 480)
            if g == 32
            else (j + 1 in (80, 160, 320, 720, 1200) or (j + 1) % 480 == 0)
        ):
            assert t.stack(losses).isfinite().all()
            v, b = measure(j + 1)
            if v > best:
                best = v
                chosen = b
                at = j + 1
            pd.DataFrame(logs).assign(selected=at).to_csv(O / f"curve{i}.csv", index=False)
            if g == 16 and j + 1 == stop:
                old = max(r["avg"] for r in logs if r["step"] <= stop - 960)
                if stop < 8640 and best - old > 0.0005 and at > stop - 960:
                    stop += 1440
                else:
                    break
    save("best", chosen)
    print(i, at, stop, best, logs[-1]["avg"], flush=True)
