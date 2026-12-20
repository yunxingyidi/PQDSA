"""Exact Top-2048. Ties favor earlier positions. CUDA outputs an unordered set."""

import ctypes as ct

import torch as t

from pqdsa.methods.scan import P, ptr

MODES = ("stable", "threshold", "progressive")
K = 2048
_dispatch = ct.CDLL("build/progressive.so").topk_dispatch
_dispatch.argtypes = [ct.c_int] * 7 + [P, ct.POINTER(P)]


def stable_indices(y, valid):
    return y.masked_fill(~valid, -t.inf).argsort(dim=1, descending=True, stable=True)[:, :K]


class ThresholdSelector:
    """Reuse scan's projection/masks. Its score buffer becomes compact scratch storage."""

    def __init__(self, scan, offset=0, positions=None):
        b, n, g, stride, shift, stream, _ = scan.callargs
        if not 0 <= offset < 16 or n % 4096 or n > 2**24:
            raise ValueError((offset, n))
        if positions is not None:
            if (
                positions.shape != (b,)
                or positions.device != scan.x.device
                or positions.dtype not in (t.int32, t.int64)
            ):
                raise ValueError("positions must be an integer vector on the scan device")
            if not ((positions >= K - 1) & (positions < n)).all():
                raise ValueError("each query must have at least 2048 visible tokens")
            positions = positions.int().contiguous()

        def buf(*shape):
            return t.empty(*shape, device=scan.x.device, dtype=t.int32)

        self.scan = scan
        self.count = buf(b)
        self.threshold = scan.y.new_empty(b)
        self.ids = buf(b, K)
        self.buffers = [buf(b, n), self.count, self.threshold, self.ids, buf(b, n >> shift), positions]
        self.args = (b, n, g, offset, stride, shift, stream, ptr(scan.args + self.buffers))

    def call(self, stage):
        if _dispatch(stage, *self.args):
            raise RuntimeError(f"Top-K stage {stage} failed")

    def select(self, mode):
        if mode not in ("progressive", "threshold"):
            raise ValueError(mode)
        self.call(0)  # full score on every 16th position
        self.call(1)  # rank 160 of sample
        self.call(2 if mode == "progressive" else 3)  # high-bit bound or complete scoring
        self.call(4)  # GPU fallback if fewer than K survivors
        self.call(5)  # radix select, then resolve ties by position
        return self.ids.long()


def retrieve(scan, positions, mode="stable", offset=0):
    """Route shared-history causal queries or independent decode rows."""
    if mode == "stable":
        scores = scan.score()
        return stable_indices(
            scores, t.arange(scores.shape[1], device=scores.device) <= positions[:, None]
        )
    scan.prep()
    return ThresholdSelector(scan, offset, positions).select(mode)
