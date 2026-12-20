"""Spawn-safe settings. Do not import torch before selecting a GPU."""

import os

from pqdsa.methods.blocks import DEFAULT_BLOCK, Blocks

layout = Blocks(int(os.getenv("AQDSA_BLOCK", DEFAULT_BLOCK)))
trained = os.getenv("AQDSA_TRAINED") == "1"
topk = os.getenv("AQDSA_TOPK", "stable")
output = layout.folder("longbench_trained" if trained else "e42")
if topk != "stable":
    output = output / topk
