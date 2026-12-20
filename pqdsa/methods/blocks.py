"""Position-dependent PQ banks. A size of zero means one bank for the whole layer."""

from dataclasses import dataclass
from pathlib import Path

BLOCK_SIZES = (0, 4096, 8192, 16384, 32768, 65536, 131072)
DEFAULT_BLOCK = 8192
TRAIN_LENGTH = 131072


@dataclass(frozen=True)
class Blocks:
    size: int = DEFAULT_BLOCK

    def __post_init__(self):
        if self.size not in BLOCK_SIZES:
            raise ValueError(f"block size must be one of {BLOCK_SIZES}")

    @property
    def banks(self):
        return TRAIN_LENGTH // self.size if self.size else 1

    def width(self, n):
        """A short sequence only touches the first bank."""
        width = min(n, self.size or n)
        if n <= 0 or n % width:
            raise ValueError(f"pad length {n} to a multiple of {width}")
        return width

    def count(self, n):
        return n // self.width(n)

    def for_length(self, state, n):
        count = self.count(n)
        if any(v.shape[0] != self.banks for v in state):
            raise ValueError(f"expected {self.banks} trained banks for block_size={self.size}")
        if count <= self.banks:
            return tuple(v[:count] for v in state)
        # Match the original 256K extrapolation rule.
        import torch

        return tuple(torch.cat([v, v[-1:].expand(count - self.banks, *v.shape[1:])]) for v in state)

    def folder(self, root):
        base = Path("results") / root
        return (
            base
            if self.size == DEFAULT_BLOCK
            else base / ("shared" if not self.size else f"block_{self.size}")
        )

    def train_dir(self, g):
        return self.folder("train") / f"{g}x1"

    def weights(self, layer, g, trained=False):
        if g not in (16, 32) or layer not in range(27):
            raise ValueError((layer, g))
        if trained:
            return self.train_dir(g) / f"best_{layer}.pt"
        if self.size != DEFAULT_BLOCK:
            raise ValueError(
                "Frozen weights require --block-size 8192. Train this layout first and use --trained."
            )
        return Path(f"weights/{g}x1/{layer}.pt")
