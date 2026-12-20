"""Prepare a single real, shared native DSA prefix, one layer at a time."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch as t
import torch.nn.functional as F
from safetensors import safe_open

from bench.longbench.model import native, root

DEFAULT = Path("results/e2e128")


class Weights:
    def __init__(self):
        self.cfg = native.DotsDSAConfig.from_pretrained(root)
        self.files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.shards = {p: safe_open(root / p, framework="pt") for p in set(self.files.values())}
        assert self.cfg.num_hidden_layers == 27 and self.cfg.index_topk == 2048

    def get(self, name):
        return self.shards[self.files[name]].get_tensor(name)

    def layer(self, i, device):
        with t.device("meta"):
            layer = native.DotsDecoderLayer(self.cfg, i)
        layer.load_state_dict(
            {k: self.get(f"model.layers.{i}.{k}").to(device) for k in layer.state_dict()}, assign=True
        )
        return layer.eval()


def project(a, x, pos):
    q = native.partial_rotary(a.q_proj(x).view(1, -1, 16, 192), pos, a.config)
    latent, pe = a.kv_a_proj_with_mqa(x).split((512, 64), -1)
    kv = t.cat((a.kv_a_layernorm(latent), native.rotary(pe.unsqueeze(2), pos, a.config).squeeze(2)), -1)
    iq, ik, iw = a.indexer(x, x, pos)[0]
    return q[0], kv[0], iq[0], ik[0], iw[0]


def expand(a, kv):
    pair = a.kv_b_proj(kv[:, :512]).view(-1, 16, 256)
    k, v = pair.chunk(2, -1)
    return t.cat((k, kv[:, None, 512:].expand(-1, 16, -1)), -1), v


def prefill(a, h):
    n = h.size(1)
    positions = t.arange(n, device=h.device)
    q, kv, iq, ik, iw = [
        t.cat(part)
        for part in zip(
            *(project(a, h[:, s : s + 4096], positions[None, s : s + 4096]) for s in range(0, n, 4096))
        )
    ]
    k, v = expand(a, kv)
    # Padding V to Q's dimension enables the CPU flash SDPA path.
    if not h.is_cuda:
        v = F.pad(v, (0, 64))
    k, v = k.transpose(0, 1), v.transpose(0, 1)
    kf = ik.float().T
    out = t.empty_like(h)
    for start in range(0, n, 128):
        end = min(n, start + 128)
        valid = positions[None, :end] <= positions[start:end, None]
        if end > 2048:
            score = (
                (iq[start:end].float() @ kf[:, :end]).relu_().mul_(iw[start:end, :, None].float()).sum(1)
            )
            ids = score.masked_fill_(~valid, -t.inf).topk(2048, sorted=False).indices
            valid &= t.zeros_like(valid).scatter_(1, ids, True)
        y = F.scaled_dot_product_attention(
            q[None, start:end].transpose(1, 2),
            k[None, :, :end],
            v[None, :, :end],
            attn_mask=valid,
            scale=a.scale,
        )
        out[:, start:end] = a.o_proj(y[..., :128].transpose(1, 2).reshape(1, end - start, 2048))
    return out, kv, ik


@t.inference_mode()
def prepare(folder, device, n, limit):
    from bench.longbench import fast, hadamard

    if device == "cuda":
        native.hadamard = hadamard.load()
    native.DeepseekV2MoE.moe = fast.rewrite(
        fast.original_moe, [("enumerate(tokens_per_expert)", "enumerate(tokens_per_expert.tolist())")]
    )
    weights = Weights()
    data = json.loads((folder / "input.json").read_text())
    tokens = data["tokens"][:n]
    assert len(tokens) == n
    sig = hashlib.sha256(str(tokens).encode()).hexdigest()
    prior = folder / "resume.pt"
    if prior.exists():
        d = t.load(prior, map_location="cpu", weights_only=True)
        assert d["sig"] == sig
        start = d["next"]
        x = d["x"].to(device)
        del d
    else:
        start = 0
        x = weights.get("model.embed_tokens.weight")[tokens[:-1]].to(device)[None]
    for i in range(start, limit):
        then = time.perf_counter()
        layer = weights.layer(i, device)
        y, kv, ik = prefill(layer.self_attn, layer.input_layernorm(x))
        if i == 0 and n <= 8192:
            p = t.arange(n - 1, device=device)
            ref = layer.self_attn(layer.input_layernorm(x), p[None], p, None, None, {})
            print("relative attention error", float((ref - y).float().norm() / ref.float().norm()))
            assert (ref - y).float().norm() < 0.02 * ref.float().norm()
        x.add_(y)
        del y
        if i < 26:
            for block in x.split(4096, dim=1):
                block.add_(layer.mlp(layer.post_attention_layernorm(block)))
        assert t.isfinite(x).all()
        for dst, payload in [
            (folder / f"prefix{i}.pt", {"kv": kv.cpu(), "ik": ik.cpu(), "sig": sig}),
            (prior, {"next": i + 1, "x": x.cpu(), "sig": sig}),
        ]:
            tmp = dst.with_suffix(".tmp")
            t.save(payload, tmp)
            tmp.replace(dst)
        del layer, kv, ik
        print(i, round(time.perf_counter() - then, 2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=DEFAULT)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--length", type=int, default=131072)
    ap.add_argument("--layers", type=int, default=27)
    args = ap.parse_args()
    prepare(args.dir, args.device, args.length, args.layers)
