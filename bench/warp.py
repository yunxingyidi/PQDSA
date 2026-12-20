import pandas as pd
import torch as t

from aqdsa.evaluation.data import dataset
from aqdsa.methods.binary import bits
from aqdsa.methods.pq import codes
from aqdsa.methods.scan import Scan, extend
from aqdsa.runtime import device
from aqdsa.weights import params
from bench.progressive import out45, state


@t.no_grad()
def main():
    n = 131072
    records = []
    for i in [0, 6, 13, 20, 26]:
        items = [v for _, _, length, v in dataset(i) if length == n][:8]
        q, w = [t.stack([v[name][-1] for v in items]).float().cuda() for name in ("q", "w")]
        for g in [16, 32]:
            a = extend(state(i, f"g{g}"))
            z = t.stack([codes(v["k"].cuda().float(), a).byte() for v in items])
            sc = Scan(
                t.empty(8, 128, device=device),
                a,
                z,
                (items[0]["k"][-1].cuda(), q, w, params(i)["stats"].contiguous()),
            )
            sc.call(1)
            y = sc.score()
            tau = y[:, i % 16 :: 16].topk(160).values[:, -1:]
            scale = sc.args[10][:, :, 0:1]
            weight = (sc.co[:, : 16 * 8 * g].reshape(8, 16, g * 8) / scale).round()
            bias = sc.co[:, 16 * g * 8 :, None]
            hi = weight.sign() * (weight.abs() // 16) * 16
            upper = (hi[:, :, None] @ bits[z.long()].reshape(8, 16, 8192, g * 8).mT).squeeze(2) + (
                weight - hi
            ).clamp_min(0).sum(2, True)
            mask = (upper * scale + bias).view(8, n) >= tau
            assert (mask | (y < tau)).all()
            records.append(
                dict(
                    layer=i,
                    g=g,
                    token=mask.float().mean().item(),
                    warp=mask.view(-1, 32).any(1).float().mean().item(),
                )
            )
    d = pd.DataFrame(records)
    d.to_csv(out45 / "warp.csv", index=False)
    print(d.groupby("g").mean())


if __name__ == "__main__":
    main()
