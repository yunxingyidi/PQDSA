#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="${AQDSA_ENV:-$HOME/miniconda3/envs/kvquant}/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
action=${1:-help}
if (( $# )); then shift; fi
case "$action" in
  check) exec python -m scripts.check ;;
  summary) exec python -m aqdsa.evaluation.summary "$@" ;;
  build) exec ./build.sh ;;
  scores) exec python -m scripts.longbench --scores "$@" ;;
  train|recall|baseline|progressive|test|longbench) ;;
  *) echo "Usage: ./run.sh {check|summary|build|train 16|train 32|recall|test|longbench|scores|baseline|progressive} [layers ...]"; exit 2 ;;
esac
if [[ ! -f build/pq.so || ! -f build/progressive.so || ! -f build/hadamard.so ]]; then ./build.sh; fi
if [[ "$action" == train || "$action" == recall ]]; then
  exec python -u -m "scripts.$action" "$@"
fi
if [[ "$action" == longbench ]]; then
  export OMP_NUM_THREADS=2
  exec python -u -m scripts.longbench "$@"
fi
case "$action" in
  test) exec python -u -m tests.routes ;;
  baseline)
    python -u -m bench.baseline 0 6 13 20 26
    python -u -m bench.short
    python -u -m bench.live
    python -m bench.baseline_report ;;
  progressive)
    python -u -m bench.progressive 0 6 13 20 26
    python -u -m bench.warp
    python -m bench.progressive_report ;;
esac
