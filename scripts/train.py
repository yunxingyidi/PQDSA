"""Train one PQ configuration without modifying the frozen models."""

import argparse

from aqdsa.methods.blocks import Blocks
from scripts.options import add_layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", type=int, choices=(16, 32))
    parser.add_argument("layers", type=int, nargs="*", default=list(range(27)))
    add_layout(parser, training=True)
    args = parser.parse_intermixed_args()
    if not all(i in range(27) for i in args.layers):
        parser.error("layer must be 0..26")
    import torch

    from aqdsa.training.trainer import fit

    layout = Blocks(args.block_size)
    print("Output", layout.train_dir(args.groups))
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.layers:
            fit(i, args.groups, layout)


if __name__ == "__main__":
    main()
