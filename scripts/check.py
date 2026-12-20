"""Offline integrity checks. No CUDA context or model load required."""

import hashlib
import json
from pathlib import Path

import torch


def main():
    hashes = {}
    for row in Path("weights/SHA256SUMS").read_text().splitlines():
        h, f = row.split()
        hashes[Path(f)] = h
    assert len(hashes) == 81
    for i in range(27):
        for label in ["16x1", "32x1", "eq"]:
            f = Path(f"weights/{label}/{i}.pt")
            assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[f], f
            d = torch.load(f, weights_only=True, map_location="cpu")
            if label == "eq":
                assert d["stats"].shape == (2, 128)
                continue
            g = int(label[:2])
            shapes = dict(
                transform=(16, 128, 128),
                centers=(16, g, 256, 128 // g),
                basis=(16, g * 8, 128),
                bias=(16, 128),
            )
            assert set(d) == set(shapes)
            for k, shape in shapes.items():
                assert d[k].shape == shape and torch.isfinite(d[k]).all(), (f, k)
        required = [f"test_short/{i}.pt", f"train16/train{i}.npz"]
        for j in range(2):
            required.extend([f"train32/{j}_{i}.pt", f"train_long/cap{j}_{i}.pt"])
        for row in json.loads(Path("data/train16/manifest.json").read_text())["docs"]:
            if row["split"] in ("train", "val"):
                required.append(f"train16/{row['name']}_{i}.pt")
        for folder in ("test_long", "test256"):
            required.extend(
                f"{folder}/{task}{j}_{i}.pt" for task in ["multikey", "triviaqa"] for j in range(6)
            )
        for file in required:
            assert (Path("data") / file).stat().st_size > 0, file
    print("Verified 27 layers, 54 PQ checkpoints, 27 EQ files and capture file inventory.")


if __name__ == "__main__":
    main()
