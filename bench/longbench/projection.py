import inspect
import textwrap

import torch

import bench.longbench.fast as fast
from bench.longbench.model import native


def make_projection():
    src = textwrap.dedent(inspect.getsource(fast.original_attention))
    src = src[src.index("    c = self.config") : src.index("    if cache is not None:")]
    src = (
        "def project(self, x, position_ids):\n"
        + src
        + "    return q,k,v,*self.indexer(x,qr,position_ids)[0]\n"
    )
    env = vars(native).copy()
    exec(src, env)
    return env["project"]


class ProjectionGraph:
    def __init__(self, fn, layer, x, pos):
        self.x = x.clone()
        self.pos = pos.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(layer, self.x, self.pos)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        # Use the native rotary computation. Capture must never freeze cached angles.
        assert native.rotary is fast.original_rotary
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = fn(layer, self.x, self.pos)

    def __call__(self, x, pos):
        self.x.copy_(x)
        self.pos.copy_(pos)
        self.graph.replay()
        return self.outputs
