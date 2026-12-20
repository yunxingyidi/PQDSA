import torch as t

from aqdsa.runtime import device

LENS = [16384, 32768, 65536, 131072]


def samples(i, steps):
    # Uniform samples fill unused slots, keeping the E28 block layout.
    g = t.Generator(device=device).manual_seed(30000 + i)

    def rand(n, *shape):
        return t.randint(n, shape, device=device, generator=g)

    rows = []
    for n, start, num in zip(LENS, (0, 24, 36, 39), (24, 12, 3, 3)):
        docs = rand(num, steps // 4, 8, 1) + start
        qs = rand(256, steps // 4, 8, 16)
        u = rand(4096, steps // 4, 8, 384)
        slots = t.arange(384, device=device) // (384 // (n // 4096))
        base = u + slots * 4096
        # Preserve RNG advancement for the frozen training recipe.
        _ = rand(512, steps // 4, 8, 16, 4, 2)
        _ = rand(65536, steps // 4, 8, 128)
        more = rand(4096, steps // 4, 8, 384) + slots * 4096
        pair = t.zeros(steps // 4, 8, 128, device=device, dtype=t.long)
        base = t.stack([base, more], -1).flatten(-2)
        rows.append(t.cat([docs, qs, base, pair], 2))
    return rows
