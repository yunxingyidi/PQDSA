"""CUDA workspace for batched encode, Gaussian query, 8-bit packing and scoring."""

import ctypes as ct

import torch as t

from pqdsa.methods.binary import bits
from pqdsa.methods.blocks import Blocks
from pqdsa.runtime import device

P = ct.c_void_p
lib = ct.CDLL("build/pq.so").pq_dispatch
lib.argtypes = [ct.c_int] * 6 + [P, ct.POINTER(P)]


def ptr(args):
    return (P * len(args))(*[a.data_ptr() if a is not None else 0 for a in args])


class Scan:
    def __init__(self, x, state, z, extra=None):
        tr, c, d, beta = state
        self.x = x
        b = len(x)
        nb, l, g = z.shape[-3:]
        if l < 4096 or l & (l - 1) or g not in (16, 32) or len(d) < nb or len(beta) < nb:
            raise ValueError(f"invalid scan shape {z.shape}")
        if z.ndim not in (3, 4) or (z.ndim == 4 and len(z) != b):
            raise ValueError("expected shared or per-query codes")
        self.width = l
        n = nb * l
        self.mat = t.cat([d[:nb].reshape(-1, 128), beta[:nb]])
        self.co = x.new_empty(b, len(self.mat))
        self.y = x.new_empty(b, n)
        mask = t.empty(b, nb, 9 * g // 8, device=device, dtype=t.long)
        aff = x.new_empty(b, nb, 2)
        self.z = z.contiguous().byte()
        self.args = [None] * 7
        if extra is not None:
            k, q, w, stats = extra
            self.args = [
                k,
                tr[nb - 1].T.contiguous(),
                c[nb - 1].transpose(1, 2).contiguous(),
                self.z,
                q,
                w,
                stats,
            ]
        self.args += [x, self.co, mask, aff, self.z, self.y]
        assert all(a is None or (a.is_cuda and a.is_contiguous()) for a in self.args)
        self.callargs = (
            b,
            n,
            g,
            0 if z.ndim == 3 else n,
            l.bit_length() - 1,
            t.cuda.current_stream().cuda_stream,
            ptr(self.args),
        )

    def call(self, op):
        if lib(op, *self.callargs):
            raise RuntimeError(op)

    def prep(self):
        t.mm(self.x, self.mat.T, out=self.co)
        self.call(2)

    def score(self):
        self.prep()
        self.call(3)
        return self.y

    def verify(self, count=2):
        b, n, g, stride, *_ = self.callargs
        nb = n // self.width
        a = self.co[:, : nb * g * 8].reshape(b, nb, g * 8)
        s = a.abs().amax(-1, True).clamp_min(1.0e-12) * (1.0 / 255)
        w = (a / s).round()
        z = self.z.view(-1, nb, self.width, g)
        for j in range(min(count, b)):
            f = bits[z[j % len(z)].long()].view(nb, self.width, g * 8)
            ref = (
                t.bmm(w[j, :, None], f.transpose(1, 2)).squeeze(1) * s[j]
                + self.co[j, nb * g * 8 :, None]
            )
            assert t.equal(ref.flatten(), self.y[j]), (g, (ref.flatten() - self.y[j]).abs().max())


def extend(data):
    return Blocks().for_length(data, 262144)
