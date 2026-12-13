#!/bin/bash
# B1: frozen step-2 labeler (rules untouched) on held-out CUTLASS family: 14_ampere_tf32_tensorop_gemm, sm_86.
# Only change vs ~/scout/sass: Params size read from KPARAM_INFO instead of hard-coded 0x170 (diff saved).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
R=$PWD/raw/B1; mkdir -p $R; S=$R/SUMMARY.txt; : > $S
say(){ echo "$*" | tee -a $S; }
. venv/bin/activate; pip -q install -r requirements.txt
C=${CUTLASS_DIR:-$PWD/cutlass}
sed 's/0x170/PSIZE/g; s/^import sys, re$/import sys, re, os\nPSIZE = int(os.environ["PSIZE"], 16)/' gt.py > steps/gt_b1.py
sed 's/0x170/PSIZE/g; s/^import re, sys, collections$/import re, sys, collections, os\nPSIZE = int(os.environ["PSIZE"], 16)/' label.py > steps/label_b1.py
diff label.py steps/label_b1.py > $R/label_frozen.diff || true
say "label.py diff lines (size param only): $(grep -c '^[<>]' $R/label_frozen.diff)"
SRC=$C/examples/14_ampere_tf32_tensorop_gemm/ampere_tf32_tensorop_gemm.cu
INC="-I$C/include -I$C/tools/util/include -I$C/examples/common -std=c++17 -arch=sm_86"
K='_ZN7cutlass6KernelINS_4gemm6kernel4Gemm'
for v in G O3; do
  [ $v = G ] && F="-G" || F="-O3 -lineinfo"
  t=$SECONDS; nvcc $INC $F -cubin -o $R/g_$v.cubin $SRC 2> $R/nvcc_$v.log
  cuobjdump -sass $R/g_$v.cubin > $R/g_$v.sass; cuobjdump -elf $R/g_$v.cubin > $R/g_$v.elf
  awk -v k="$K" '/Function :/{p=index($0,k)>0} p' $R/g_$v.sass > $R/k_$v.sass
  awk -v k="$K" '/\.nv\.info\./{p=index($0,k)>0} p' $R/g_$v.elf > $R/k_$v.nvinfo
  P=$(grep -A2 EIATTR_KPARAM_INFO $R/k_$v.nvinfo | grep -o 'Size *: *0x[0-9a-f]*' | head -1 | grep -o '0x[0-9a-f]*')
  say "build $v $((SECONDS-t))s kernels=$(grep -c 'Function :' $R/g_$v.sass) gemm_kernel_lines=$(wc -l < $R/k_$v.sass) params_size=$P nparams=$(grep -c EIATTR_KPARAM_INFO $R/k_$v.nvinfo)"
  eval "P_$v=$P"
done
[ "$P_G" = "$P_O3" ] && say "CHECK PASS: Params size equal in -G and -O3 ($P_G)" || say "CHECK FAIL: sizes $P_G vs $P_O3"
export PSIZE=$P_O3
python steps/gt_b1.py $R/g_G.cubin $R/k_O3.sass > $R/gt.tsv 2> $R/gt.log; say "$(cat $R/gt.log)"
say "gt leaves=$(wc -l < $R/gt.tsv) classes: $(cut -f5 $R/gt.tsv | sort | uniq -c | tr -s ' ' | tr '\n' ' ')"
python steps/label_b1.py $R/k_O3.sass $R/gt.tsv --table > $R/label_table.tsv
tail -2 $R/label_table.tsv | tee -a $S
say "misses: $(awk -F'\t' 'NF==6 && $4!=$5{printf "%s(%s->%s) ", $3, $4, $5}' $R/label_table.tsv | cut -c1-400)"
say "in-sample (00_basic_gemm, scout E11): 29/33=0.88, majority 0.48"
