"""Evaluate the frozen or newly trained banks on paired causal captures."""

import argparse

from aqdsa.methods.blocks import DEFAULT_BLOCK, Blocks
from scripts.options import add_layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layers", type=int, nargs="*", default=list(range(27)))
    parser.add_argument("--groups", type=int, choices=(16, 32), help="omit for both")
    add_layout(parser)
    args = parser.parse_intermixed_args()
    groups = (args.groups,) if args.groups else (16, 32)
    layout = Blocks(args.block_size)
    if args.block_size != DEFAULT_BLOCK and not args.trained:
        parser.error("non-default blocks require --trained")
    for i in args.layers:
        if i not in range(27):
            parser.error("layer must be 0..26")
        for g in groups:
            path = layout.weights(i, g, args.trained)
            if not path.exists():
                parser.error(
                    f"missing {path}. Run ./run.sh train {g} {i} --block-size {args.block_size}"
                )
    folder = layout.folder("recall_trained" if args.trained else "recall")
    if args.groups:
        folder = folder / f"{args.groups}x1"
    if args.topk != "stable":
        folder = folder / args.topk
    folder.mkdir(parents=True, exist_ok=True)
    print("Output", folder)
    from aqdsa.evaluation.recall import evaluate

    for i in args.layers:
        evaluate(i, folder, args.trained, layout, groups, args.topk)


if __name__ == "__main__":
    main()
