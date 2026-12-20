import json
from pathlib import Path

import torch as t

long = Path("data/test_long")


def read(p):
    return t.load(p, map_location="cpu", mmap=True, weights_only=False)


LENGTHS = [32768, 65536, 131072, 262144]


def examples(i):
    cache = read(f"data/test_short/{i}.pt")
    for item in json.loads(Path("data/test_short/manifest.json").read_text()):
        task = item["task"]
        j = item["index"]
        n = item["length"]
        yield task, j, n, cache[item["sha256"]]
        if n == 32768:
            for n2, d in read(long / f"{task}{j}_{i}.pt").items():
                yield task, j, n2, d


def dataset(i):
    for task, j, n, v in examples(i):
        if n >= 32768:
            yield task, j, n, v
    for task in ["multikey", "triviaqa"]:
        for j in range(6):
            yield task, j, 262144, read(Path(f"data/test256/{task}{j}_{i}.pt"))[262144]
