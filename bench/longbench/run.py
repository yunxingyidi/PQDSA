import hashlib
import json
import os
import random
import time
import traceback
from pathlib import Path

import bench.longbench.pipeline as pipe
from bench.longbench.config import layout, trained
from bench.longbench.config import output as O

source = Path("data/longbench")
tasks = ["hotpotqa", "triviaqa", "multifieldqa_zh", "passage_retrieval_en", "lcc"]


def read(p):
    return json.loads(p.read_text())


def put(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(p)


def worker(rank, gpu, conn, shared):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    try:
        from bench.longbench.direct import serve

        serve(rank, conn, shared)
    except Exception:
        traceback.print_exc()
        conn.send(("failed", traceback.format_exc()))
        raise


def sample():
    dataset = read(source / "manifest.json")
    group = []
    for task in tasks:
        rng = random.Random("E42-2026-" + task)
        rows = [r for r in dataset if r["task"] == task and r["length"] > 4096]
        lo = [r for r in rows if r["length"] <= 8192]
        a = rng.sample(lo, min(4, len(lo)))
        a += rng.sample([r for r in rows if r["length"] > 8192], 12 - len(a))
        group.append(a)
    rows = [r for band in zip(*group) for r in band]
    assert len(set(r["key"] for r in rows)) == 60
    f = O / "manifest.json"
    if f.exists():
        assert rows == read(f)
    else:
        put(f, rows)
    return rows


def main():
    from tokenizers import Tokenizer

    from bench.longbench.model import root

    pipe.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    rows = sample()
    digest = hashlib.sha256()
    for i in range(27):
        for f in [layout.weights(i, 16, trained), layout.weights(i, 32, trained), f"weights/eq/{i}.pt"]:
            digest.update(Path(f).read_bytes())
    sig = digest.hexdigest()
    pending = []
    for r in rows:
        f = O / "parts" / (r["key"] + ".json")
        old = read(source / "parts" / f.name)
        assert old["sha"] == r["sha"] and "native" in old["predictions"]
        if f.exists():
            o = read(f)
            assert o["sha"] == r["sha"] and o["weights"] == sig
            continue
        pending.append(r)
    if not pending:
        return
    pair = pipe.visible_pair()
    print("loading", time.strftime("%T"), pair, len(pending), flush=True)
    p = pipe.Pipeline(worker, pair)
    try:
        r = min(rows, key=lambda r: r["length"])
        jobs = [pipe.make_job(r, 2, "native", 8)]
        x, info = p.run(jobs, 1, 2)
        prev = read(source / "parts" / (r["key"] + ".json"))["predictions"]["native"]
        assert x[0] == prev["ids"][:8]
        put(O / "replay.json", dict(key=r["key"], ids=x[0], weights=sig))
        print("native replay OK", r["key"], flush=True)
        while pending:
            r = pending.pop(0)
            group = [r]
            # Avoid padding, retain capacity incl. decode.
            j = next(
                (
                    j
                    for j, a in enumerate(pending)
                    if a["limit"] == r["limit"] and a["length"] + r["length"] + 2 * r["limit"] <= 14500
                ),
                None,
            )
            if j is not None:
                group.append(pending.pop(j))
            jobs = [pipe.make_job(a, 2, m + "_direct") for a in group for m in ("16", "32")]
            if sum(len(j["tokens"]) + j["limit"] for j in jobs) > 27000:
                res = [p.run([job], 1, 2) for job in jobs]
                ids = [v[0][0] for v in res]
                info = {"seconds": sum(v[1]["seconds"] for v in res)}
            else:
                ids, info = p.run(jobs, len(group), 2)
            for j, a in enumerate(group):
                f = O / "parts" / (a["key"] + ".json")
                pred = {"native": read(source / "parts" / f.name)["predictions"]["native"]}
                for m, res in zip(["g16", "g32"], ids[2 * j : 2 * j + 2], strict=True):
                    pred[m] = dict(ids=res, text=pipe.tok.decode(res, skip_special_tokens=True))
                put(f, dict(key=a["key"], sha=a["sha"], weights=sig, predictions=pred))
            print(
                time.strftime("%T"),
                len(pending),
                [a["key"] for a in group],
                round(info["seconds"], 2),
                flush=True,
            )
    finally:
        p.close()


if __name__ == "__main__":
    main()
