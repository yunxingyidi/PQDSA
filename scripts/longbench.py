"""Paired LongBench replay. Pass settings to the two spawned stages before CUDA initialization."""

import argparse
import os

from pqdsa.methods.blocks import DEFAULT_BLOCK, Blocks
from scripts.options import add_layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_layout(parser)
    parser.add_argument("--scores", action="store_true")
    args = parser.parse_args()
    layout = Blocks(args.block_size)
    if args.block_size != DEFAULT_BLOCK and not args.trained:
        parser.error("non-default block size requires --trained")
    if not args.scores:
        for i in range(27):
            for g in (16, 32):
                f = layout.weights(i, g, args.trained)
                if not f.is_file():
                    parser.error(f"missing {f}")
    os.environ.update(
        AQDSA_BLOCK=str(layout.size), AQDSA_TRAINED=str(int(args.trained)), AQDSA_TOPK=args.topk
    )
    from bench.longbench.run import O
    from bench.longbench.run import main as run

    print("Output", O)
    if not args.scores:
        (O / "parts").mkdir(parents=True, exist_ok=True)
        run()
    if not (O / "replay.json").exists():
        parser.error(f"no replay in {O}")
    from bench.longbench.report import summarize

    summarize()


if __name__ == "__main__":
    main()
