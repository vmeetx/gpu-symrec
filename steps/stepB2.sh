#!/bin/bash
# B2: parameter layout (struct or flat arguments, and size) of one sm_90a xmma kernel from libcublasLt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
R=$PWD/raw/B2; mkdir -p $R; S=$R/SUMMARY.txt; : > $S
say(){ echo "$*" | tee -a $S; }
LIB=$(readlink -f ${CUDA_HOME:-/usr/local/cuda}/lib64/libcublasLt.so)
cuobjdump -lelf $LIB > $R/lelf.txt
say "ELFs=$(wc -l < $R/lelf.txt) sm_90=$(grep -c 'sm_90\.' $R/lelf.txt) sm_90a=$(grep -c 'sm_90a' $R/lelf.txt)"
cd $R; PICK=""; n=0
for e in $(grep -o '[^ ]*sm_90a\.cubin' lelf.txt | head -400); do   # xmma names are unmangled sm90_xmma_*
  n=$((n+1)); cuobjdump -xelf "$e" "$LIB" > /dev/null
  if grep -aq sm90_xmma "$e"; then
    cuobjdump -elf "$e" | grep -o '\.nv\.info\.[^ ]*' | sed 's/\.nv\.info\.//' | sort -u > "fn_$e.txt"
    grep -q xmma "fn_$e.txt" && { PICK=$e; break; }
  fi
  rm -f "$e" "fn_$e.txt"
done
[ -n "$PICK" ] || { say "FAIL: no xmma-named kernel in first $n sm_90 cubins"; exit 1; }
K=$( (grep 'sm90_xmma_gemm' "fn_$PICK.txt" || grep xmma "fn_$PICK.txt") | head -1)
say "sm90_xmma_gemm kernels in cubin: $(grep -c sm90_xmma_gemm fn_$PICK.txt || true)"
say "cubin $PICK (tried $n): kernels=$(wc -l < fn_$PICK.txt) xmma=$(grep -c xmma fn_$PICK.txt)"
say "kernel: ${K:0:160}"
say "demangled: $(echo "$K" | c++filt | cut -c1-200)"
cuobjdump -elf "$PICK" > elf.txt
awk -v k="$K" '/\.nv\.info\./{p=index($0,k)>0} p' elf.txt > k.nvinfo
grep -A2 EIATTR_KPARAM_INFO k.nvinfo | grep -o 'Ordinal.*' | tr -s ' \t' ' ' > k.params
say "nparams=$(wc -l < k.params) | $(head -2 k.params | tr '\n' '|')"
say "CBANK_PARAM_SIZE: $(grep -A3 EIATTR_CBANK_PARAM_SIZE k.nvinfo | grep -o 'Value:.*' | head -1)"
cuobjdump -sass "$PICK" | awk -v k="$K" '/Function :/{p=index($0,k)>0} p' > k.sass
say "sass_lines=$(wc -l < k.sass) uniq_c0=$(grep -o 'c\[0x0\]\[0x[0-9a-f]*\]' k.sass | sort -u | wc -l) c0_insns=$(grep -c 'c\[0x0\]\[0x' k.sass)"
say "debug: $(readelf -S "$PICK" 2>/dev/null | grep -o '\.debug_[a-z]*' | sort -u | tr '\n' ' ')"
