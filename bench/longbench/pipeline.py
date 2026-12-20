"""Two independent GPU stages with two bounded BF16 activation slots."""

import collections
import hashlib
import json
import multiprocessing as mp
import os
import time
from functools import lru_cache
from pathlib import Path

tok = None
root = Path("data/longbench")
caps = [32768, 8192, 16384]


def truncate(tokens, cap):
    return tokens if len(tokens) <= cap else tokens[: cap // 2] + tokens[-cap // 2 :]


def receive(conn, kind):
    if not conn.poll(420):
        raise TimeoutError(kind)
    result = conn.recv()
    if result[0] != kind:
        raise RuntimeError(result)
    return result


def visible_pair():
    """Keep the caller's CUDA order and isolate one visible device per child."""
    import torch

    devices = os.getenv("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    pair = [device.strip() for device in devices[:2]]
    if len(set(pair)) != 2 or not all(pair) or torch.cuda.device_count() < 2:
        raise RuntimeError("LongBench requires two visible GPUs. Set CUDA_VISIBLE_DEVICES=0,1 or another pair.")
    return pair


class Pipeline:
    def __init__(self, worker, gpus):
        ctx = mp.get_context("spawn")
        self.shared = ctx.RawArray("H", 2 * 32768 * 2048)
        self.children = []
        self.pipes = []
        try:
            for rank, gpu in enumerate(gpus):
                a, b = ctx.Pipe()
                child = ctx.Process(target=worker, args=(rank, gpu, b, self.shared), daemon=True)
                child.start()
                b.close()
                self.children.append(child)
                self.pipes.append(a)
            for p in self.pipes:
                receive(p, "ready")
        except BaseException:
            self.close()
            raise

    def close(self):
        for p in self.pipes:
            try:
                p.send("quit")
            except OSError:
                pass
        for child in self.children:
            child.join(5)
            if child.is_alive():
                child.terminate()
                child.join()

    def run(self, jobs, micro=2, depth=2, trace=False):
        assert 1 <= len(jobs) <= 4 and micro in (1, 2) and depth in (1, 2)
        a, b = self.pipes
        for p in self.pipes:
            p.send("reset")
        for p in self.pipes:
            receive(p, "reset")
        ids = [[] for _ in jobs]
        hashes = [hashlib.sha256() for _ in jobs]
        spans = [[], []]
        started = time.monotonic()

        def execute(batches, repeat=False):
            # Only recycle a ring entry after stage 1 finishes consuming it.
            outstanding = collections.deque()

            def finish():
                ring, slots = outstanding.popleft()
                _, idx, (tokens, hidden), t0, t1 = receive(b, "done")
                assert idx == ring
                spans[1].append((t0, t1))
                for row, (s, token) in enumerate(zip(slots, tokens, strict=True)):
                    if trace:
                        hashes[s].update(hidden[row * 4096 : (row + 1) * 4096])
                    if token != 100001:
                        ids[s].append(token)
                    job = jobs[s]
                    if token in job["stop"] or len(ids[s]) == job["limit"]:
                        active.remove(s)
                if repeat:
                    remaining = [s for s in slots if s in active]
                    if remaining:
                        ready.append(remaining)

            ready = collections.deque(batches)
            tick = 0
            while ready or outstanding:
                if len(outstanding) == depth or not ready:
                    finish()
                    continue
                slots = ready.popleft()
                req = []
                inputs = []
                for s in slots:
                    j = jobs[s]
                    n = len(j["tokens"])
                    start = n + len(ids[s]) - 1 if ids[s] else 0
                    inputs.append(ids[s][-1:] if start else j["tokens"])
                    req.append(
                        (
                            s,
                            j["mode"],
                            start,
                            len(inputs[-1]),
                            n + j["limit"] - 1,
                            j["stop"] if len(j["stop"]) > 1 else [],
                        )
                    )
                ring = tick % depth
                tick += 1
                a.send((ring, req, inputs, trace))
                _, idx, _, t0, t1 = receive(a, "done")
                assert idx == ring
                spans[0].append((t0, t1))
                b.send((ring, req, None, trace))
                outstanding.append((ring, slots))

        active = set(range(len(jobs)))
        execute([[s] for s in sorted(active)])
        prefill = time.monotonic() - started
        slots = sorted(active)
        execute([slots[i : i + micro] for i in range(0, len(slots), micro)], True)
        rounds = max(map(len, ids))
        elapsed = time.monotonic() - started
        overlap = sum(
            max(0, min(e0, e1) - max(s0, s1)) for (s0, e0), (s1, e1) in zip(spans[0][1:], spans[1][:-1])
        )
        return ids, dict(
            seconds=elapsed,
            prefill=prefill,
            overlap=overlap,
            rounds=rounds,
            micro=micro,
            depth=depth,
            hidden=[x.hexdigest() for x in hashes] if trace else [],
        )


@lru_cache(maxsize=2)
def prompts(task):
    return json.loads((root / "inputs" / f"{task}.json").read_text())


def make_job(r, cap, mode, limit=None):
    tokens = truncate(prompts(r["task"])[r["index"]], caps[cap])
    assert len(tokens) == r["length"] and hashlib.sha256(str(tokens).encode()).hexdigest() == r["sha"]
    stop = [100001]
    if r["task"] == "samsum":
        stop.append(tok.encode("\n", add_special_tokens=False).ids[-1])
    return dict(tokens=tokens, stop=stop, mode=mode, limit=limit or r["limit"], key=r["key"], cap=cap)
