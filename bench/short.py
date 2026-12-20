import pandas as pd
import torch as t

from pqdsa.evaluation.data import examples
from pqdsa.weights import params
from bench.baseline import O, bench, checks

if __name__ == "__main__":
    with t.cuda.stream(t.cuda.Stream()):
        t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        rows = []
        for i in [0, 6, 13, 20, 26]:
            items = [v for _, _, n, v in examples(i) if n == 16384]
            for b in (1, 8):
                rows.append(bench(i, 16384, items, b, params(i)["stats"].contiguous()))
        pd.concat(rows).to_csv(O / "short.csv", index=False)
        pd.DataFrame(checks).to_csv(O / "shortchecks.csv", index=False)
