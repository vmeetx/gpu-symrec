#!/bin/bash
# B7: unfitted re-score of the 23 canary words against the 360-B LinearCombinationRelu rebuild (B6), plus 90-word coverage over 3 fp16 shapes.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH CP=${CUDA_HOME:-/usr/local/cuda}
R=$PWD/raw/B7; mkdir -p $R; S=$R/SUMMARY.txt; : > $S
say(){ echo "$*" | tee -a $S; }
. venv/bin/activate
[ -s raw/B6/g.cubin ] || { say "FAIL: run stepB6.sh first"; exit 1; }
: > $R/none.txt
PSIZE=0x168 python steps/gt_b1.py raw/B6/g.cubin $R/none.txt > $R/gt360.tsv 2> /dev/null
say "gt leaves=$(wc -l < $R/gt360.tsv)  last=$(tail -1 $R/gt360.tsv | cut -f1,4 | tr '\t' ' ')"
python steps/b5_join.py $R/gt360.tsv raw/B4/words_fp16.txt > $R/join_unfitted.txt
say "UNFITTED: $(tail -1 $R/join_unfitted.txt)"
grep -E '^\+(248|252|280|288|304)' $R/join_unfitted.txt | cut -c1-110 | tee -a $S > /dev/null
nvcc -std=c++17 -O1 -I$CP/include steps/canary.cu -o raw/canary -L$CP/lib64 -lcupti -lcublas -lcublasLt -lcuda
A=()
for sh in fp16 fp16b fp16c; do
  raw/canary $R/dump_$sh.tsv $sh > /dev/null
  python steps/match.py $R/dump_$sh.tsv --words > $R/words_$sh.txt
  A+=($R/dump_$sh.tsv $R/words_$sh.txt)
  say "$sh: $(grep -m1 SCORE $R/words_$sh.txt | cut -c1-90)"
done
python steps/b7_cov.py $R/gt360.tsv "${A[@]}" > $R/cov.txt
grep -E 'kernels|COUNTS' $R/cov.txt | tee -a $S > /dev/null
grep -E '^  \+' $R/cov.txt | cut -c1-120 | head -10 | tee -a $S > /dev/null
