#!/bin/bash
# Step 3 (read-only target check): one sm_86 GEMM kernel from libcublasLt.so. No full-library dump.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
R=$PWD/raw/step3; mkdir -p $R; S=$R/SUMMARY.txt; : > $S
say(){ echo "$*" | tee -a $S; }
LIB=$(readlink -f ${CUDA_HOME:-/usr/local/cuda}/lib64/libcublasLt.so)
say "lib $LIB $(stat -c%s $LIB)B"
t=$SECONDS; cuobjdump -lelf $LIB > $R/lelf.txt
say "ELFs total=$(wc -l < $R/lelf.txt) sm_86=$(grep -c 'sm_86' $R/lelf.txt) list_secs=$((SECONDS-t))"
cd $R
# extract sm_86 cubins one at a time until one holds a kernel with gemm in its name (cap 25)
PICK=""; n=0
for e in $(grep -o '[^ ]*sm_86[^ ]*\.cubin' lelf.txt | head -25); do
  n=$((n+1)); cuobjdump -xelf "$e" "$LIB" > /dev/null
  cuobjdump -sass "$e" | grep -o 'Function : [^ ]*' | cut -c12- > "fn_$e.txt" || true
  if grep -qi gemm "fn_$e.txt"; then PICK=$e; break; fi
  rm -f "$e" "fn_$e.txt"
done
[ -n "$PICK" ] || { say "FAIL: no gemm kernel in first $n sm_86 cubins"; exit 1; }
K=$(grep -i gemm "fn_$PICK.txt" | head -1)
say "cubin $PICK (tried $n): kernels=$(wc -l < fn_$PICK.txt) gemm_named=$(grep -ci gemm fn_$PICK.txt)"
say "picked kernel: ${K:0:150}"
cuobjdump -sass "$PICK" | awk -v k="$K" '/Function :/{p=index($0,k)>0} p' > k.sass
cuobjdump -elf "$PICK" > elf.txt
awk -v k="$K" '/\.nv\.info\./{p=index($0,k)>0} p' elf.txt > k.nvinfo
grep -A2 EIATTR_KPARAM_INFO k.nvinfo | grep -o 'Ordinal.*' | tr -s ' \t' ' ' > k.params
nvdisasm -c "$PICK" > nvdisasm.txt 2>&1 || true
say "params: n=$(wc -l < k.params) | $(head -3 k.params | tr '\n' '|')"
say "CBANK_PARAM_SIZE: $(grep -A3 EIATTR_CBANK_PARAM_SIZE k.nvinfo | grep -o 'Value:.*' | head -1)"
say "sass_lines=$(wc -l < k.sass) uniq_c0_offsets=$(grep -o 'c\[0x0\]\[0x[0-9a-f]*\]' k.sass | sort -u | wc -l) c0_insns=$(grep -c 'c\[0x0\]\[0x' k.sass)"
say "debug sections: $(readelf -S "$PICK" 2>/dev/null | grep -o '\.debug_[a-z]*\|\.nv_debug[a-z_]*' | sort -u | tr '\n' ' ')"
say "symtab: $(readelf -s "$PICK" 2>/dev/null | wc -l) entries, FUNC=$(readelf -s "$PICK" 2>/dev/null | grep -c FUNC); demangled sample: $(echo "$K" | c++filt | cut -c1-100)"
say "strings>=8 in cubin: $(strings -n 8 "$PICK" | wc -l); nvdisasm lines=$(wc -l < nvdisasm.txt)"
