#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
for name in pq progressive hadamard; do
  /usr/local/cuda/bin/nvcc -arch=sm_89 -O3 -std=c++17 -shared -Xcompiler -fPIC "cuda/$name.cu" -o "build/$name.tmp.so"
  mv "build/$name.tmp.so" "build/$name.so"
done
