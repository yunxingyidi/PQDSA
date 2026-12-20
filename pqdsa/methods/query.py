import torch as t


def native(q, k, w, pos):
    y = ((q @ k.T).relu() * w[:, :, None]).sum(1)
    return y.masked_fill_(t.arange(len(k), device=k.device) > pos[:, None], -t.inf)


def slopes(q, stat):
    mu, var = stat
    return t.special.ndtr((q @ mu) / ((q.square() @ var).clamp_min(1.0e-12).sqrt()))


def effective(q, w, mode, params):
    a = slopes(q, params["stats"]) if mode == "diag" else params["fixed"] if mode == "fixed" else 0.5
    return ((w * a)[:, :, None] * q).sum(1)
