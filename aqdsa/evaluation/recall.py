import pandas as pd
import torch as t

from aqdsa.evaluation.data import dataset
from aqdsa.methods.blocks import Blocks
from aqdsa.methods.pq import codes
from aqdsa.methods.query import effective, native
from aqdsa.methods.scan import Scan
from aqdsa.methods.topk import ThresholdSelector
from aqdsa.runtime import device
from aqdsa.weights import load_state, params


@t.no_grad()
def evaluate(i, O, trained, layout=Blocks(), groups=(16, 32), topk="stable"):
    path = O / f"test{i}.parquet"
    if path.exists():
        return
    models = {str(g): load_state(i, g, layout.weights(i, g, trained)) for g in groups}
    p = params(i)
    frames = []
    for task, j, n, v in dataset(i):
        k, q, w = [v[key].cuda().float() for key in ("k", "q", "w")]
        pos = v["pos"].cuda().long()
        x = effective(q, w, "diag", p).contiguous()
        batch = 32 if n == 262144 else 64
        idx = t.cat(
            [
                native(r, k, s, u).topk(2048).indices
                for r, s, u in zip(q.split(batch), w.split(batch), pos.split(batch))
            ]
        )
        data = {}
        for m, state in models.items():
            a = layout.for_length(state, n)
            z = codes(k, a, layout)
            records = []
            for start in range(0, len(q), batch):
                sl = slice(start, start + batch)
                sc = Scan(x[sl], a, z)
                y = sc.score()
                if j == 0 and start == 0:
                    sc.verify(1)
                y.masked_fill_(t.arange(n, device=device) > pos[sl, None], -t.inf)
                values = y.topk(4096).values[:, [2047, 4095]]
                gold = y.gather(1, idx[sl])
                hits = []
                for r, cut in zip((2048, 4096), values.unbind(1)):
                    cut = cut[:, None]
                    left = r - (y > cut).sum(1, True)
                    ties = (y == cut).cumsum(1, dtype=t.int32).gather(1, idx[sl])
                    hits.append(((gold > cut) | ((gold == cut) & (ties <= left))).float().mean(1))
                hit = t.stack(hits, 1)
                if j == 0 and start == 0:
                    ranking = y.argsort(dim=1, descending=True, stable=True)[:, :4096]
                    tr = t.zeros_like(y, dtype=t.bool).scatter_(1, idx[sl], True)
                    assert t.equal(
                        hit, tr.gather(1, ranking).view(batch, 2, 2048).sum(2).cumsum(1) / 2048
                    )
                if topk != "stable":
                    # Full scores above provide the independent reference and Coverage@4096.
                    # Reuse only packed query parameters for the selector, never the full scores.
                    selected = ThresholdSelector(sc, i % 16, pos[sl]).select(topk)
                    truth = t.zeros_like(y, dtype=t.bool).scatter_(1, idx[sl], True)
                    selected_hit = truth.gather(1, selected).float().mean(1)
                    if not t.equal(selected_hit, hit[:, 0]):
                        raise RuntimeError("Top-K recall mismatch")
                    if j == 0 and start == 0:
                        assert t.equal(selected.sort(1).values, ranking[:, :2048].sort(1).values)
                    hit[:, 0] = selected_hit
                records.append(hit)
            data[m], data[m + "_cov"] = t.cat(records).unbind(1)
        df = pd.DataFrame(t.stack(list(data.values()), 1).cpu().numpy(), columns=list(data))
        frames.append(df.assign(layer=i, doc=f"{task}_{j}", category=task, n=n, pos=pos.cpu().numpy()))
    df = pd.concat(frames, ignore_index=True)

    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    print(i, df.groupby("n")[list(models)].mean())
