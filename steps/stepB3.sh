#!/bin/bash
# B3: canary tracing of cuBLAS kernel launch args via CUPTI driver callbacks (base shape, Sgemm + LtMatmul).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
CU=${CUDA_HOME:-/usr/local/cuda}; CP=$CU; [ -d $CU/extras/CUPTI/include ] && CP=$CU/extras/CUPTI   # CUPTI lives in the main tree on this install
R=$PWD/raw/B3; mkdir -p $R; S=$R/SUMMARY.txt; : > $S
say(){ echo "$*" | tee -a $S; }
. venv/bin/activate
t=$SECONDS
nvcc -std=c++17 -O1 -I$CP/include steps/canary.cu -o raw/canary -L$CP/lib64 -lcupti -lcublas -lcublasLt -lcuda 2> $R/nvcc.log
say "build $((SECONDS-t))s"
t=$SECONDS
LD_LIBRARY_PATH=$CP/lib64:${LD_LIBRARY_PATH:-} raw/canary $R/dump.tsv base > $R/run.log 2>&1 || { say "RUN FAILED: $(tail -2 $R/run.log)"; exit 1; }
say "run $((SECONDS-t))s: $(tr '\n' ' ' < $R/run.log)"
say "launches captured: total=$(grep -c '^K' $R/dump.tsv) undecoded=$(grep -c '^U' $R/dump.tsv || true)"
python steps/match.py $R/dump.tsv > $R/match.txt
python steps/match.py $R/dump.tsv --words > $R/match_words.txt
grep '^##\|SCORE' $R/match.txt | cut -c1-200 | tee -a $S
