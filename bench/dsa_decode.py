"""Paired batch-one generation on two GPUs with an identical native DSA prefix."""

import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import time
from pathlib import Path

import torch as t
from torch.nn import functional as F

from bench.dsa_prefix import DEFAULT, Weights, expand, project
from bench.longbench import hadamard
from bench.longbench.model import native
from bench.longbench.stage import batch_mlp


class DecodeLayer:
    """Graphs include projections, routing, cache update, sparse attention and residual."""

    def __init__(self, layer, i, prefix, pos, n, modes, pool):
        from bench.baseline import native_dispatch, pointers
        from pqdsa.methods.pq import codes
        from pqdsa.methods.scan import Scan
        from pqdsa.methods.topk import ThresholdSelector
        from pqdsa.weights import load_state, params

        self.layer = layer
        self.buf = t.zeros(1, 1, 2048, dtype=t.bfloat16, device="cuda")
        self.pos = pos
        self.n = n
        self.i = i
        self.kv = self.buf.new_zeros(n, 576)
        self.kv[:-1].copy_(prefix["kv"])
        self.k = self.buf.new_zeros(n, 128)
        self.k[:-1].copy_(prefix["ik"])
        self.seq = t.arange(n, device="cuda")
        self.scans = {}
        self.graphs = {}
        self.native_dispatch = native_dispatch
        self.stream = t.cuda.current_stream()
        self.iq = self.buf.new_empty(1, 8, 128)
        self.iw = self.buf.new_empty(1, 8)
        self.ik = self.buf.new_empty(1, 128)
        self.y = t.empty(1, n, device="cuda")
        self.ptr = pointers([self.k, self.iq, self.iw, self.y, None])
        self.step = pos.int()
        for g in (16, 32):
            state = load_state(i, g)
            z = codes(self.k.float(), state).byte()
            sc = Scan(
                t.empty(1, 128, device="cuda"),
                state,
                z,
                (self.ik, self.iq.float(), self.iw.float(), params(i)["stats"].contiguous()),
            )
            self.scans[g] = (sc, ThresholdSelector(sc, i % 16, self.step))
        self.buf.normal_()
        # The current encoded token is written at the end, then moved to its
        # logical position. The spare final slot is invisible until the last step.
        for mode in modes:
            for _ in range(2):
                ref, idx = self.attention(mode)
            graph = t.cuda.CUDAGraph()
            with t.cuda.graph(graph, pool=pool, stream=self.stream):
                result, ids = self.attention(mode)
            graph.replay()
            assert t.equal(idx.sort().values, ids.sort().values)
            t.testing.assert_close(ref, result, rtol=0.03, atol=0.03)
            self.graphs[mode] = (graph, result, ids)
            self.verify(mode)

    def attention(self, mode):
        l = self.layer
        a = l.self_attn
        q, kv, iq, ik, iw = project(a, l.input_layernorm(self.buf), self.pos[None])
        self.kv.index_copy_(0, self.pos, kv)
        self.iq.copy_(iq)
        self.iw.copy_(iw)
        if mode == "native":
            self.k.index_copy_(0, self.pos, ik)
            if self.native_dispatch(
                1, 1, self.n, 8192, self.n // 8192, self.stream.cuda_stream, self.ptr
            ):
                raise RuntimeError("native score failed")
            y = self.y.masked_fill_(self.seq > self.pos, -t.inf)
            ids = y.topk(2048, sorted=False).indices
        else:
            g = int(mode[:2])
            sc, selector = self.scans[g]
            self.step.copy_(self.pos)
            self.ik.copy_(ik)
            sc.args[4].copy_(iq)
            sc.args[5].copy_(iw)
            sc.call(0)
            z = sc.z.view(-1, g)
            z.index_copy_(0, self.pos, z[-1:].clone())
            sc.call(1)
            sc.prep()
            if mode.endswith("full"):
                sc.call(3)
                ids = sc.y.masked_fill_(self.seq > self.pos, -t.inf).topk(2048, sorted=False).indices
            else:
                ids = selector.select("progressive")
        # Reconstruct only the selected MLA entries, identically for all routes.
        k, v = expand(a, self.kv.index_select(0, ids[0]))
        y = F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), scale=a.scale
        )
        return self.buf + a.o_proj(y.reshape(1, 1, -1)), ids

    def verify(self, mode):
        ids = self.graphs[mode][2]
        if mode == "native":
            ref = (
                (self.iq[0].float() @ self.k.float().T).relu_().mul_(self.iw[0, :, None].float()).sum(0)
            )
            valid = self.seq <= self.pos
            t.testing.assert_close(self.y[0, valid], ref[valid], rtol=0.0003, atol=0.002)
            expected = self.y.topk(2048, sorted=False).indices
        else:
            sc, _ = self.scans[int(mode[:2])]
            sc.call(3)
            sc.y.masked_fill_(self.seq > self.pos, -t.inf)
            expected = (
                sc.y.topk(2048, sorted=False).indices
                if mode.endswith("full")
                else sc.y.argsort(dim=1, descending=True, stable=True)[:, :2048]
            )
        assert t.equal(expected.sort().values, ids.sort().values), (self.i, mode)
        assert (ids <= self.pos).all()

    def run(self, x, mode):
        self.buf.copy_(x)
        graph, y, _ = self.graphs[mode]
        graph.replay()
        return y + batch_mlp(self.layer.mlp, self.layer.post_attention_layernorm(y))


@t.inference_mode()
def run(folder, n, steps, rounds, controls):
    assert n % 8192 == 0 and 8192 <= n <= 131072 and 0 < steps < 8192 and rounds >= 1
    if t.cuda.device_count() != 2:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to exactly two free cards")
    tokens = json.loads((folder / "input.json").read_text())["tokens"][:n]
    sig = hashlib.sha256(str(tokens).encode()).hexdigest()
    modes = ["native", "16", "32"] + (["16full", "32full"] if controls else [])
    native.hadamard = hadamard.load()
    weights = Weights()
    stages = []
    for rank, indices in enumerate((range(14), range(14, 27))):
        with t.cuda.device(rank):
            stream = t.cuda.Stream()
            with t.cuda.stream(stream):
                pos = t.tensor([n - steps], device="cuda")
                stage = []
                # Every graph finishes consuming its scratch before another replay.
                pool = t.cuda.graph_pool_handle()
                if rank == 0:
                    emb = weights.get("model.embed_tokens.weight").cuda()
                    token = t.tensor([tokens[n - steps]], device="cuda")
                else:
                    head = weights.get("lm_head.weight").cuda()
                    norm = native.DeepseekV2RMSNorm(2048, eps=weights.cfg.rms_norm_eps)
                    norm.load_state_dict(
                        {"weight": weights.get("model.norm.weight").cuda()}, assign=True
                    )
                for i in indices:
                    prior = t.load(
                        folder / f"prefix{i}.pt", map_location="cpu", weights_only=True, mmap=True
                    )
                    assert prior["sig"] == sig
                    layer = weights.layer(i, "cuda")
                    stage.append(DecodeLayer(layer, i, prior, pos, n, modes, pool))
                    print(i, t.cuda.memory_reserved() // 2**20, "MiB", flush=True)
                stages.append((stream, pos, stage))
                stream.synchronize()

    def generate(mode, check=False):
        ids = []
        next_id = token
        for step in range(steps):
            for rank, (stream, pos, stage) in enumerate(stages):
                with t.cuda.device(rank), t.cuda.stream(stream):
                    pos.fill_(n - steps + step)
                    if rank == 0:
                        x = emb[next_id][None]
                    else:
                        x = x.to(rank)
                    for block in stage:
                        x = block.run(x, mode)
                        if check and step in (0, steps - 1):
                            block.verify(mode)
                    if rank == 1:
                        logits = norm(x)[0] @ head.T
                        if check:
                            assert t.isfinite(logits).all()
                        pick = logits.argmax().item()
                        ids.append(pick)
                    else:
                        stream.synchronize()
            with t.cuda.device(0), t.cuda.stream(stages[0][0]):
                next_id = token.new_full((1,), pick)
        for s, _, _ in stages:
            s.synchronize()
        return ids

    outputs = {m: generate(m, True) for m in modes}
    print("checks OK", outputs, flush=True)
    rng = random.Random(1729)
    rows = []
    for r in range(rounds):
        for mode in rng.sample(modes, len(modes)):
            then = time.perf_counter()
            ids = generate(mode)
            elapsed = time.perf_counter() - then
            rows.append(
                {
                    "rep": r,
                    "method": mode,
                    "seconds": elapsed,
                    "ms": elapsed * 1000 / steps,
                    "tps": steps / elapsed,
                    "repeat_match": ids == outputs[mode],
                    "tokens": str(ids),
                }
            )
            print(r, mode, round(rows[-1]["ms"], 3), flush=True)
    med = {m: statistics.median(x["ms"] for x in rows if x["method"] == m) for m in modes}
    result = {
        "length": n,
        "steps": steps,
        "rounds": rounds,
        "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "sha": sig,
        "ms": med,
        "tps": {m: 1000 / v for m, v in med.items()},
        "speedup": {m: med["native"] / v for m, v in med.items()},
    }
    print(result)
    dest = folder / time.strftime("decode_%Y%m%d_%H%M%S")
    dest.mkdir()
    with (dest / "timings.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (dest / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=DEFAULT)
    ap.add_argument("--length", type=int, default=131072)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--controls", action="store_true")
    args = ap.parse_args()
    run(args.dir, args.length, args.steps, args.rounds, args.controls)
