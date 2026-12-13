#!/bin/bash
# B5: label the CUTLASS kernel inside cuBLAS (fp16 path, from B4) with DWARF names from a -G rebuild of the
# same GemmUniversal instance; check the cuBLAS->CUTLASS operand swap against the canary words. Needs raw/B4.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
R=$PWD/raw/B5; mkdir -p $R; S=$R/SUMMARY.txt; : > $S
say(){ echo "$*" | tee -a $S; }
. venv/bin/activate
C=${CUTLASS_DIR:-$PWD/cutlass}
W=raw/B4/words_fp16.txt; [ -s $W ] || { say "FAIL: $W missing (run stepB4.sh)"; exit 1; }
CUB=$(awk -F'\t' '$1=="P"{print $4}' raw/B4/dump_fp16.tsv | head -1); say "cuBLAS kernel Params size (B4) = $CUB B"
# canary-matched word offsets -> fake c[0x0] reads, so gt picks the 360-B struct whose leaves cover them
grep -E 'w\+' $W | grep -v ' -$' | sed -E 's/.*w\+([0-9]+).*/\1/' | while read o; do printf 'c[0x0][0x%x]\n' $((0x160 + o)); done > $R/canary_reads.txt
# CUTLASS head (53cf432) gave 368 B (E17); v3.5.1 is the CUDA 12.6-era release
OLD=cutlass-3.5.1; [ -d $OLD ] || git clone -q --depth 1 --branch v3.5.1 https://github.com/NVIDIA/cutlass $OLD
PICK=""
for V in head:$C v3.5.1:$PWD/$OLD; do
  tag=${V%%:*}; inc=${V#*:}
  for LC in ColumnMajor RowMajor; do
    t=$SECONDS; o=$R/g_${tag}_$LC
    nvcc -I$inc/include -std=c++17 -arch=sm_86 -G -cubin -DLAYOUT_C=$LC -o $o.cubin steps/b5_kernel.cu 2> $o.log || { say "build $tag C=$LC FAILED: $(grep -m1 error $o.log | cut -c1-150)"; continue; }
    P=$(cuobjdump -elf $o.cubin | grep -A2 EIATTR_KPARAM_INFO | grep -o 'Size *: *0x[0-9a-f]*' | head -1 | grep -o '0x[0-9a-f]*')
    say "build $tag C=$LC $((SECONDS-t))s Params=$P ($((P)) B)"
    [ $((P)) -eq $CUB ] && [ -z "$PICK" ] && PICK=$o
  done
done
if [ -n "$PICK" ]; then
  say "size MATCH: $(basename $PICK)"
  PSIZE=$(printf '0x%x' $CUB) python steps/gt_b1.py $PICK.cubin $R/canary_reads.txt > $R/gt.tsv 2> $R/gt.log
  python steps/b5_join.py $R/gt.tsv $W > $R/join.txt; say "$(tail -1 $R/join.txt)"
else
  # E17/E18: every rebuild is 368 B. Use v3.5.1's layout and test a single 8-B gap (cuBLAS's output_op is 24 B, ours 32 B).
  say "no size match -> score against v3.5.1 368-B layout"
  : > $R/empty_reads.txt
  PSIZE=0x170 python steps/gt_b1.py $R/g_v3.5.1_ColumnMajor.cubin $R/empty_reads.txt > $R/gt368.tsv 2> /dev/null
  python steps/b5_join.py $R/gt368.tsv $W > $R/join_nogap.txt
  python steps/b5_join.py $R/gt368.tsv $W 256 8 > $R/join_gap256.txt
  say "no gap : $(tail -1 $R/join_nogap.txt)"
  say "gap@256: $(tail -1 $R/join_gap256.txt)   (gap fitted on this data: 1 free parameter)"
  grep -E '^\+(0 |4 |56|88|248|280|288|296|304)' $R/join_gap256.txt | cut -c1-110 | tee -a $S > /dev/null
fi
head -25 $S
