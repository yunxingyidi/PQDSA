"""Single-stage product quantization, with one 256-entry dictionary per group."""

import torch as t

from pqdsa.methods.blocks import Blocks


def nearest(u, c):
    parts = []
    for a, b in zip(u.split(16), c.split(16)):
        parts.append(
            t.cat(
                [
                    (2 * t.bmm(y, b.transpose(1, 2)) - b.square().sum(2)[:, None]).argmax(2)
                    for y in a.split(4096, 1)
                ],
                1,
            )
        )
    return t.cat(parts)


def group_keys(x, l, g):
    return x.reshape(-1, l, g, 128 // g).transpose(1, 2).reshape(-1, l, 128 // g).contiguous()


def codes(k, state, blocks=Blocks()):
    u, c = state[:2]
    g = c.shape[1]
    l = blocks.width(len(k))
    nb = len(k) // l
    if len(u) < nb or len(c) < nb:
        raise ValueError("Missing codebook banks")
    a = group_keys(t.bmm(k.view(nb, l, 128), u[:nb]), l, g)
    return nearest(a, c[:nb].reshape(-1, 256, 128 // g)).view(nb, g, l).transpose(1, 2).contiguous()


def encode_block(keys, transform, centers):
    """Streaming encode, including partially filled banks."""
    g = centers.shape[0]
    projected = (keys.float() @ transform).view(-1, g, 128 // g).transpose(0, 1).contiguous()
    return nearest(projected, centers).T


def training_features(keys, u, cc, rms, blocks, bits):
    """Hard codes in the forward pass with a soft assignment gradient."""
    g = cc.shape[1]
    sizeK = keys.shape[1]
    l = sizeK // blocks
    v = keys.view(8, blocks, l, 128).transpose(0, 1).reshape(blocks, 8 * l, 128)
    r = group_keys(t.bmm(v, u[:blocks]), 8 * l, g)
    cent = cc[:blocks].reshape(-1, 256, 128 // g)
    sim = 2 * t.bmm(r, cent.transpose(1, 2)) - cent.square().sum(2)[:, None]
    z = sim.argmax(2)
    soft = (sim.view(blocks, g, 8 * l, 256) / (rms[:blocks].square() * 0.17)).softmax(3)
    proxy = soft.reshape(-1, 8 * l, 256) @ bits
    feat = bits[z] + (proxy - proxy.detach())
    feat = feat.view(blocks, g, 8, l, 8).permute(0, 2, 3, 1, 4).reshape(blocks * 8, l, g * 8)
    return feat
