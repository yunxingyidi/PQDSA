import inspect
import textwrap

import torch
import torch as t

from bench.longbench.model import native

BaseCache = native.DotsDSACache


class CPUCache(BaseCache):
    def __init__(self):
        super().__init__()
        self.history = {}

    def update(self, k, v, layer):
        if layer not in self.history:
            self.history[layer] = [(k.contiguous().cpu(), v.contiguous().cpu())]
            return k, v
        hist = self.history[layer]
        hist.append((k, v))
        return tuple(t.cat([pair[j].to(k.device) for pair in hist], dim=2) for j in range(2))


class AppendCache(CPUCache):
    """Keep prefill off device until first decode, then append only the new KV."""

    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity
        self.buffers = {}
        self.lengths = {}

    def update(self, k, v, layer):
        if layer not in self.lengths:
            self.lengths[layer] = k.size(2)
            return super().update(k, v, layer)
        start = self.lengths[layer]
        end = start + k.size(2)
        assert end <= self.capacity
        if layer not in self.buffers:
            a, b = self.history.pop(layer)[0]
            pair = []
            for old in (a, b):
                shape = (*old.shape[:2], self.capacity, old.size(3))
                buf = torch.empty(shape, device=k.device, dtype=old.dtype)
                buf[:, :, :start].copy_(old)
                pair.append(buf)
            self.buffers[layer] = pair
        self.lengths[layer] = end
        for buf, new in zip(self.buffers[layer], (k, v)):
            buf[:, :, start:end].copy_(new)
        return tuple(buf[:, :, :end] for buf in self.buffers[layer])


def rewrite(fn, substitutions, **extra):
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in substitutions:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    env = dict(fn.__globals__, **extra)
    exec(src, env)
    return env[fn.__name__]


def attention(graphs=None):
    # Use the original native forward source, already patched by Generator.load.
    # The patched callable has no on-disk source, so read the unpatched method saved at import.
    src = textwrap.dedent(inspect.getsource(original_attention))
    a = src.index("            scores = torch.einsum")
    b = src.index("            indices = scores.topk", a)
    c = src.index("            selected = ", b)
    assert src[a:c].count("scores =") == 2 and "topk(" in src[b:c]
    # All valid positions retained up through K. Invoke router for encoding even then.
    block = """            short = key_length <= c.index_topk or (length == key_length and end <= c.index_topk)
            scores = indices = None
            if not short and self.router.mode != 'linear_direct':
"""
    block += "                if fp_keys is None: fp_keys = ik.float()\n"
    block += textwrap.indent(src[a:b].replace("ik.float()", "fp_keys"), "    ")
    block += "                if self.router.mode == 'native':\n"
    block += textwrap.indent(src[b:c], "        ")
    block += """            indices = self.router(start,end,iq,ik,iw,valid,scores,indices)
            if not short:
"""
    end = src.index("        mask = valid", c)
    src = src[:a] + block + textwrap.indent(src[c:end], "    ") + src[end:]
    src = src.replace("    chunks = []", "    fp_keys = None\n    chunks = []")
    env = vars(native).copy()
    if graphs is not None:
        a = src.index("    qr = ")
        b = src.index("    if cache is not None:", a)
        # Graph outputs are overwritten on replay. AppendCache copies new K/V,
        # whereas the CPU fallback retains the original tensor references.
        branch = """    replay = (batch == length == 1 and isinstance(cache, AppendCache)
              and self.layer in cache.lengths)
    if replay:
        q,k,v,iq,ik,iw = graphs[self.layer](x,position_ids)
    else:
"""
        src = src[:a] + branch + textwrap.indent(src[a:b], "    ") + src[b:]
        marker = "projected = self.indexer(x, qr, position_ids)"
        assert src.count(marker) == 1
        src = src.replace(
            marker, "projected = [(iq, ik, iw)] if replay else self.indexer(x, qr, position_ids)"
        )
        env.update(graphs=graphs, AppendCache=AppendCache)
    exec(src, env)
    return env["forward"]


original_attention = native.DotsAttention.forward
original_moe = native.DeepseekV2MoE.moe
original_rotary = native.rotary
_factors = {}


def rotary():
    # Cache the same sin/cos result only while the identical positions tensor is live.
    src = textwrap.dedent(inspect.getsource(original_rotary))
    start = src.index("    freq =")
    end = src.index("    x = torch.cat((x[..., 0::2]", start)
    body = """    key = (device, dim, x.dtype, id(config))
    cached = factors.get(key)
    if cached is None or cached[0].data_ptr() != position_ids.data_ptr() or cached[0].shape != position_ids.shape:
"""
    body += textwrap.indent(src[start:end], "    ")
    body += """        factors[key] = (position_ids, cos, sin)
    else:
        _, cos, sin = cached
"""
    env = dict(vars(native), factors=_factors)
    exec(src[:start] + body + src[end:], env)
    return env["rotary"]


def activate(graphs=None):
    # The HF loop otherwise synchronizes a GPU scalar for every one of 64 experts.
    moe = rewrite(
        original_moe, [("enumerate(tokens_per_expert)", "enumerate(tokens_per_expert.tolist())")]
    )
    attn = attention(graphs)
    rope = rotary()
    native.DeepseekV2MoE.moe = moe
    native.DotsAttention.forward = attn
    native.rotary = rope
    # New attention forward copied the module globals, so update its direct PE call too.
    attn.__globals__["rotary"] = rope
