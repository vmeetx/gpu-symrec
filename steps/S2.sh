#!/bin/bash
# Step 2: CUTLASS 00_basic_gemm (real kernel, unmodified) for sm_86, -G vs -O3 -lineinfo.
# Ground truth = DWARF offset->field of the 368-B Params struct; baseline labeler scored against it.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
R=raw/step2; mkdir -p $R; S=$R/SUMMARY.txt; : > $S
say(){ echo "$*" | tee -a $S; }
[ -d venv ] || python3 -m venv venv; . venv/bin/activate; pip -q install -r requirements.txt
[ -d cutlass ] || { git clone -q --filter=blob:none https://github.com/NVIDIA/cutlass && git -C cutlass checkout -q 53cf432; }
say "cutlass $(git -C cutlass log -1 --format=%h) nvcc $(nvcc --version | grep -o 'V[0-9][0-9.]*')"
SRC=cutlass/examples/00_basic_gemm/basic_gemm.cu
INC="-Icutlass/include -Icutlass/tools/util/include -Icutlass/examples/common -std=c++17 -arch=sm_86"
K='_ZN7cutlass6KernelINS_4gemm6kernel4Gemm'
for v in G O3; do
  [ $v = G ] && F="-G" || F="-O3 -lineinfo"
  t=$SECONDS; nvcc $INC $F -cubin -o $R/gemm_$v.cubin $SRC 2> $R/nvcc_$v.log
  cuobjdump -sass $R/gemm_$v.cubin > $R/gemm_$v.sass
  cuobjdump -elf  $R/gemm_$v.cubin > $R/gemm_$v.elf
  awk -v k="$K" '/Function :/{p=index($0,k)>0} p' $R/gemm_$v.sass > $R/k_$v.sass
  awk -v k="$K" '/\.nv\.info\./{p=index($0,k)>0} p' $R/gemm_$v.elf > $R/k_$v.nvinfo
  P=$(grep -A2 EIATTR_KPARAM_INFO $R/k_$v.nvinfo | grep -o 'Ordinal.*' | tr -s ' \t' ' ')
  DBG=$(readelf -S $R/gemm_$v.cubin 2>/dev/null | grep -o '\.debug_[a-z]*' | sort -u | tr '\n' ' ')
  NC=$(grep -o 'c\[0x0\]\[0x[0-9a-f]*\]' $R/k_$v.sass | sort -u | wc -l)
  say "build $v [$F] $((SECONDS-t))s $(stat -c%s $R/gemm_$v.cubin)B kernels=$(grep -c 'Function :' $R/gemm_$v.sass) | $P | uniq_c0=$NC | $DBG"
done
say "G indexed param copy loads (LDC c[0x0][R+0x160]): $(grep -c 'LDC R[0-9]*, c\[0x0\]\[R[0-9]*+0x160\]' $R/k_G.sass)"
python gt.py $R/gemm_G.cubin $R/k_O3.sass > $R/gt_params.tsv 2> $R/gt.log
say "$(cat $R/gt.log)"
say "gt leaves=$(wc -l < $R/gt_params.tsv) classes: $(cut -f5 $R/gt_params.tsv | sort | uniq -c | tr -s ' ' | tr '\n' ' ')"
python label.py $R/k_O3.sass $R/gt_params.tsv --table > $R/label_table.tsv
tail -2 $R/label_table.tsv | tee -a $S
say "misses: $(awk -F'\t' 'NF==6 && $4!=$5{printf "%s(%s->%s) ", $3, $4, $5}' $R/label_table.tsv)"
P2=$(tail -2 $R/label_table.tsv | grep -o 'pad_reads=[0-9]*')
[ "$P2" = "pad_reads=0" ] && say "2c CHECK PASS: every -O3 params read lands on a DWARF field" || say "2c CHECK FAIL: $P2"
