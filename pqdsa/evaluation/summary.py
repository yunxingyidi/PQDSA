"""Paired routing metrics from frozen per-query traces or a new evaluation."""

import sys
from pathlib import Path

import pandas as pd


def summarize(folder=None):
    parts = []
    for i in range(27):
        if folder:
            row = pd.read_parquet(Path(folder) / f"test{i}.parquet")
        else:
            keys = ["layer", "n", "doc", "pos"]
            row = pd.read_parquet(f"results/e41/test{i}.parquet", columns=keys + ["best", "best_cov"])
            ref = pd.read_parquet(f"results/e39/test{i}.parquet", columns=keys + ["early", "early_cov"])
            assert row[keys].equals(ref[keys])
            row = row.rename(columns={"best": "16", "best_cov": "16_cov"})
            row[["32", "32_cov"]] = ref[["early", "early_cov"]]
        assert row.layer.eq(i).all()
        parts.append(row)
    df = pd.concat(parts, ignore_index=True)
    metrics = [m for m in ("16", "32", "16_cov", "32_cov") if m in df]
    if any(not part[metrics].notna().all().all() for part in parts):
        raise ValueError("mixed configurations")
    result = df.groupby("n")[metrics].mean() * 100
    result["queries"] = df.groupby("n").size()
    result.to_csv(Path(folder or "results") / "routing.csv")
    print(result.round(4))


if __name__ == "__main__":
    summarize(*sys.argv[1:])
