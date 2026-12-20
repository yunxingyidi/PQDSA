import torch as t

from aqdsa.methods.binary import bits
from aqdsa.methods.pq import group_keys, nearest
from aqdsa.runtime import device


@t.no_grad()
def initialize(i, g, ds, layout):
    banks = layout.banks
    # Same three 128K training histories. Query-weighted PCA, random orthogonal mixing.
    k = (
        ds[0][-3 * 131072 :]
        .reshape(3, banks, layout.width(131072), 128)
        .transpose(0, 1)[:, :, ::4]
        .reshape(banks, -1, 128)
        .double()
    )
    x = ds[1].flatten(0, 1).double()
    mu = k.mean(1, True)
    eye = t.eye(128, device=device, dtype=t.double)
    u = t.linalg.cholesky(x.T @ x / len(x) + 1e-5 * x.square().mean() * eye)
    y = (k - mu) @ u
    _, v = t.linalg.eigh(y.mT @ y)
    gen = t.Generator(device=device).manual_seed(3800 + i)

    def rot(n):
        return t.linalg.qr(t.randn(n, n, device=device, dtype=t.double, generator=gen)).Q

    tr = u @ v @ rot(128)
    tr = tr / ((k - mu) @ tr).std(1, keepdim=True).clamp_min(1e-7)
    ctr = (mu @ tr).view(banks, g, 1, 128 // g).expand(-1, -1, 256, -1).clone()
    levels = bits.double() * 2 - 1
    if g == 32:
        ctr += levels[:, :4] + 0.5 * levels[:, 4:]
    else:
        ctr[:, :, :, :8] += levels * 0.8
    tr = tr.float().contiguous()
    ctr = ctr.float().contiguous()
    # Use the same geometric nearest-centre rule as inference.
    a = group_keys(k.float() @ tr, k.size(1), g)
    z = nearest(a, ctr.view(-1, 256, 128 // g)).view(banks, g, -1).transpose(1, 2)
    f = bits[z].reshape(banks, k.size(1), 8 * g).double()
    h = f - f.mean(1, True)
    d = t.linalg.solve(h.mT @ h + 0.01 * t.eye(8 * g, device=device), h.mT @ (k - mu))
    beta = (mu - f.mean(1, True) @ d).squeeze(1)
    return tr, ctr, d.float().contiguous(), beta.float().contiguous()
