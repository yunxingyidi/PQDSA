"""One E26 pipeline stage. Import only after selecting this process's single GPU."""

import json
import time

import torch as t
from safetensors import safe_open

import bench.longbench.fast as fast
from bench.longbench import hadamard as e26_hadamard
from bench.longbench.model import native, root
from bench.longbench.projection import ProjectionGraph, make_projection


def batch_mlp(mlp, x):
    """Batch expert dispatch, retaining each individual GEMV and top-k reduction."""
    rows = x.split(1)
    if not isinstance(mlp, native.DeepseekV2MoE):
        return t.cat([mlp(row) for row in rows])
    assert mlp.ep_rank == 0
    gates = [mlp.gate(row) for row in rows]
    # A single host sync per layer. Expert IDs are unique per row and already
    # in the gate's topk order, so no sort/unsort is needed for a single token.
    ids = t.cat([idx for idx, _ in gates]).tolist()
    results = []
    for row, experts, (_, weight) in zip(rows, ids, gates):
        flat = row.view(1, -1)
        out = t.cat([mlp.experts[j](flat) for j in experts])
        y = out.view(1, len(experts), -1).to(weight.dtype).mul_(weight.unsqueeze(-1))
        results.append(y.sum(1).to(out.dtype).view_as(row) + mlp.shared_experts(row))
    return t.cat(results)


class Stage:
    def __init__(self, rank, shared):
        self.rank = rank
        self.buffer = t.frombuffer(shared, dtype=t.bfloat16).view(2, 32768, 2048)
        cfg = native.DotsDSAConfig.from_pretrained(root)
        assert cfg.num_hidden_layers == 27 and cfg.hidden_size == 2048
        assert t.cuda.device_count() == 1 and t.cuda.get_device_capability() == (8, 9)
        files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        shards = {f: safe_open(root / f, framework="pt") for f in set(files.values())}

        def read(name):
            return shards[files[name]].get_tensor(name).cuda()

        if rank == 0:
            self.emb = read("model.embed_tokens.weight")
        else:
            self.head = read("lm_head.weight")
            self.norm = native.DeepseekV2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.norm.load_state_dict({"weight": read("model.norm.weight")}, assign=True)
        native.hadamard = e26_hadamard.load()
        project = make_projection()
        graphs = {}
        self.layers = []
        for i in range(14) if not rank else range(14, 27):
            with t.device("meta"):
                layer = native.DotsDecoderLayer(cfg, i)
            layer.load_state_dict(
                {k: read(f"model.layers.{i}.{k}") for k in layer.state_dict()}, assign=True
            )
            layer.eval()
            attn = layer.self_attn
            assert attn.leader == i and attn.group_size == 1
            from bench.longbench.direct import Direct

            attn.router = Direct(i)
            x = self.emb.new_zeros((1, 1, 2048)) if not rank else self.head.new_zeros((1, 1, 2048))
            pos = t.zeros((1, 1), dtype=t.long, device="cuda")
            graphs[i] = ProjectionGraph(project, attn, x, pos)
            x.normal_()
            pos.fill_(32768)
            for a, b in zip(graphs[i](x, pos), project(attn, x, pos), strict=True):
                assert t.equal(a, b), i
            self.layers.append(layer)
        fast.activate(graphs)
        self.reset()

    def reset(self):
        self.cache = {}
        self.codes = {}
        for layer in self.layers:
            router = layer.self_attn.router
            router.z = router.buf = None

    def attend(self, block, x, request, p):
        slot, mode, _, _, _, _ = request
        attn = block.self_attn
        router = attn.router
        key = (slot, attn.layer)
        router.z = self.codes.get(key)
        if mode == "native":
            router.mode = "native"
        else:
            name, how = mode.split("_")
            router.mode = "linear_" + how
            router.b = router.books[name]
            router.learned["decoded"] = router.b["decoded"]
        y = attn(
            x,
            position_ids=p[None],
            cache_position=p,
            attention_mask=None,
            cache=self.cache[slot],
            routes={},
        )
        if mode != "native":
            self.codes[key] = router.z
        router.z = router.buf = None
        return y

    def step(self, ring, requests, inputs, trace):
        # Prefill never pads. Decode batches have shape [B,1,2048].
        batch = len(requests)
        width = requests[0][3]
        assert width == 1 or batch == 1
        pos = []
        for slot, mode, start, n, capacity, stop in requests:
            assert n == width
            if start == 0:
                assert slot not in self.cache and n > 1
                self.cache[slot] = fast.AppendCache(capacity)
            pos.append(t.arange(start, start + n, device="cuda"))
        buf = self.buffer[ring, : batch * width].view(batch, width, 2048)
        if not self.rank:
            x = self.emb[t.tensor(inputs, device="cuda")]
        else:
            x = buf.cuda()
        for block in self.layers:
            h = (
                t.cat([block.input_layernorm(v) for v in x.split(1)])
                if batch > 1
                else block.input_layernorm(x)
            )
            a = [self.attend(block, row, r, p) for row, r, p in zip(h.split(1), requests, pos)]
            x = x + (a[0] if batch == 1 else t.cat(a))
            h = (
                t.cat([block.post_attention_layernorm(v) for v in x.split(1)])
                if batch > 1
                else block.post_attention_layernorm(x)
            )
            x = x + (block.mlp(h) if batch == 1 else batch_mlp(block.mlp, h))
        if self.rank == 0:
            buf.copy_(x)  # blocking D2H before publishing this ring entry
            return None
        hidden = t.cat([self.norm(v[:, -1:]) for v in x.split(1)])
        picks = []
        for row, req in zip(hidden.split(1), requests):
            logits = row[0] @ self.head.T
            if req[2] == 0:
                assert t.isfinite(logits).all()
                if req[-1]:
                    logits[:, req[-1]] = -t.inf
            picks.append(logits.argmax())
        ids = t.stack(picks).tolist()
        return ids, hidden.view(t.uint8).cpu().numpy().tobytes() if trace else None


@t.inference_mode()
def serve(rank, conn, shared):
    stage = Stage(rank, shared)
    conn.send(("ready", rank))
    while True:
        msg = conn.recv()
        if msg == "quit":
            return
        if msg == "reset":
            stage.reset()
            conn.send(("reset", rank))
            continue
        ring, requests, inputs, trace = msg
        start = time.monotonic()
        output = stage.step(ring, requests, inputs, trace)
        conn.send(("done", ring, output, start, time.monotonic()))
