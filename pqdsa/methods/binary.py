"""First-order bit features and straight-through sign plus 8-bit magnitude projection."""

import torch as t

from pqdsa.runtime import device

bits = ((t.arange(256, device=device)[:, None] >> t.arange(8, device=device)) & 1).float()


def project(x, d):
    co = t.bmm(x, d.transpose(1, 2))
    scale = co.detach().abs().amax(2, True).clamp_min(1e-12) / 255
    u = co / scale
    return u + (u.round() - u).detach(), scale


def score_codes(x, z, basis, bias):
    """Full blockwise reference for validation."""
    nb, l, g = z.shape
    w, s = project(x.expand(nb, -1, -1), basis[:nb])
    y = t.bmm(w, bits[z].reshape(nb, l, 8 * g).transpose(1, 2)) * s + (x @ bias[:nb].T).T[:, :, None]
    y = y.transpose(0, 1).reshape(len(x), -1)
    return y


def score_samples(xx, feat, basis, beta, blocks):
    """Score 8 sampled documents, sharing the query projection within each bank."""
    batch = xx.shape[1]
    g = feat.shape[-1] // 8
    l = feat.shape[1]
    sizeK = l * blocks
    xx = xx.reshape(-1, 128)
    wt, scale = project(xx.expand(blocks, -1, -1), basis[:blocks])
    bias = (xx @ beta[:blocks].T).T
    dot = t.bmm(wt.reshape(blocks * 8, batch, g * 8), feat.transpose(1, 2))
    y = (dot.view(blocks, -1, l) * scale + bias[:, :, None]).transpose(0, 1).reshape(-1, sizeK)
    return y
