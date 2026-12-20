"""Common CLI settings. CUDA is only initialized after checking inputs."""

from aqdsa.methods.blocks import BLOCK_SIZES, DEFAULT_BLOCK


def add_layout(parser, *, training=False):
    parser.add_argument(
        "--block-size",
        type=int,
        choices=BLOCK_SIZES,
        default=DEFAULT_BLOCK,
        help="tokens per PQ bank, 0 shares one bank across the layer",
    )
    if not training:
        parser.add_argument(
            "--trained", action="store_true", help="use results/train instead of frozen weights"
        )
        parser.add_argument("--topk", choices=("stable", "threshold", "progressive"), default="stable")
