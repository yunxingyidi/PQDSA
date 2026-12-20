import torch as t

from pqdsa.methods.blocks import Blocks
from pqdsa.runtime import device


def params(i):
    return t.load(f"weights/eq/{i}.pt", map_location=device, weights_only=True)


def load_state(i, g, path=None):
    book = t.load(path or Blocks().weights(i, g), map_location="cpu", weights_only=True)
    return tuple(book[key].to(device).contiguous() for key in ("transform", "centers", "basis", "bias"))
