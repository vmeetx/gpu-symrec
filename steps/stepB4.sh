#!/bin/bash
# B4: canary sweep over the other kernels cuBLAS selects (small m, transposed A, split-k, fp16 tensor op).
# Checks whether every API argument lands verbatim in the launched kernel's arguments. Needs raw/canary from stepB3.
set -euo pipefail
cd "$(dirname "$0")/.."
CU=${CUDA_HOME:-/usr/local/cuda}; CP=$CU; [ -d $CU/extras/CUPTI/include ] && CP=$CU/extras/CUPTI
R=$PWD/raw/B4; mkdir -p $R; S=$R/SUMMARY.txt; : > $S
say(){ echo "$*" | tee -a $S; }
. venv/bin/activate
[ -x raw/canary ] || { say "FAIL: raw/canary missing (run stepB3.sh first)"; exit 1; }
for sh in base tinym tn splitk fp16; do
  t=$SECONDS
  if LD_LIBRARY_PATH=$CP/lib64:${LD_LIBRARY_PATH:-} raw/canary $R/dump_$sh.tsv $sh > $R/run_$sh.log 2>&1; then
    python steps/match.py $R/dump_$sh.tsv > $R/match_$sh.txt
    python steps/match.py $R/dump_$sh.tsv --words > $R/words_$sh.txt
    say "[$sh] $((SECONDS-t))s launches=$(grep -c '^K' $R/dump_$sh.tsv) undecoded=$(grep -c '^U' $R/dump_$sh.tsv || true)"
    grep '^##' $R/match_$sh.txt | sed 's/^## /   K /' | cut -c1-150 | tee -a $S > /dev/null
    grep 'SCORE' $R/match_$sh.txt | sed 's/^ *SCORE /   S /' | cut -c1-170 | tee -a $S > /dev/null
  else
    say "[$sh] RUN FAILED: $(tail -1 $R/run_$sh.log)"
  fi
done
say "distinct kernels across shapes: $(cat $R/dump_*.tsv 2>/dev/null | grep '^K' | cut -f3 | sort -u | wc -l)"
head -25 $S
