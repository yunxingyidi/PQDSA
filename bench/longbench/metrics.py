import sys
from pathlib import Path

out = Path("data/longbench")
off = out / "official"
sys.path[:0] = [str(p.resolve()) for p in [out, out / "deps"]]
from official.eval import dataset2metric
from official.eval import scorer as scorer


def metric(r, text):
    if r["task"] in ["trec", "triviaqa", "samsum", "lsht"]:
        text = text.lstrip("\n").split("\n")[0]
    return max(dataset2metric[r["task"]](text, a, all_classes=r["all_classes"]) for a in r["answers"])
