#!/bin/bash
# Reproduce the laptop (sm_86) results: bash steps/run_all.sh   (needs an sm_86 GPU, CUDA 12.x with cuBLAS + CUPTI; ~11 min)
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf raw/step2 raw/step3 raw/B1 raw/B2 raw/B3 raw/B4 raw/B5 raw/B6 raw/B7
for s in S2.sh S3.sh stepB1.sh stepB2.sh stepB3.sh stepB4.sh stepB5.sh stepB6.sh stepB7.sh; do
  echo "##### $s"; bash steps/$s > /dev/null; done
for d in step2 step3 B1 B2 B3 B4 B5 B6 B7; do echo "== $d"; cat raw/$d/SUMMARY.txt; done
