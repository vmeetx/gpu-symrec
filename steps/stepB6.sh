#!/bin/bash
# B6: which epilogue op makes GemmUniversal Params 360 B? Screen sizeof(Op::Params) on host, then -G build any 32-B op.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
R=$PWD/raw/B6; mkdir -p $R; S=$R/SUMMARY.txt; : > $S
say(){ echo "$*" | tee -a $S; }
C=${CUTLASS_DIR:-$PWD/cutlass}; say "CUTLASS=$(basename $C) ($(git -C $C describe --tags --always 2>/dev/null || echo ?))"
E='cutlass::epilogue::thread'
OPS=(
 "$E::LinearCombination<float,1,float,float>"
 "$E::LinearCombination<float,1,float,float,$E::ScaleType::NoBetaScaling>"
 "$E::LinearCombination<float,1,float,float,$E::ScaleType::OnlyAlphaScaling>"
 "$E::LinearCombination<float,1,float,float,$E::ScaleType::Nothing>"
 "$E::LinearCombinationClamp<float,1,float,float>"
 "$E::LinearCombinationRelu<float,1,float,float>"
 "$E::LinearCombinationGELU<float,1,float,float>"
 "$E::LinearCombinationSigmoid<float,1,float,float>"
 "$E::LinearCombinationSilu<float,1,float,float>"
 "$E::LinearCombinationHardSwish<float,1,float,float>"
 "$E::LinearCombinationRelu0<float,1,float,float>"
)
HDR='#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/thread/linear_combination_clamp.h"
#include "cutlass/epilogue/thread/linear_combination_relu.h"
#include "cutlass/epilogue/thread/linear_combination_relu0.h"
#include "cutlass/epilogue/thread/linear_combination_gelu.h"
#include "cutlass/epilogue/thread/linear_combination_sigmoid.h"
#include "cutlass/epilogue/thread/linear_combination_silu.h"
#include "cutlass/epilogue/thread/linear_combination_hardswish.h"
#include <cstdio>'
HIT=""
for op in "${OPS[@]}"; do
  n=$(echo "$op" | sed -E 's/.*thread::([A-Za-z0-9]+)<.*(ScaleType::([A-Za-z]+))?.*/\1/'); sc=$(echo "$op" | grep -o 'ScaleType::[A-Za-z]*' || true); n="$n${sc:+/${sc#ScaleType::}}"
  printf '%s\nint main(){printf("%%zu\\n",sizeof(%s::Params));}\n' "$HDR" "$op" > $R/sz.cu
  if nvcc -std=c++17 -I$C/include $R/sz.cu -o $R/sz 2> $R/sz.log; then
    z=$($R/sz); say "$(printf '%-36s Params=%s B' "$n" "$z")"
    [ "$z" = 32 ] && [ -z "$HIT" ] && HIT="$op"
  else say "$(printf '%-36s n/a (%s)' "$n" "$(grep -m1 -o 'error.*' $R/sz.log | cut -c1-60)")"; fi
done
[ -n "$HIT" ] || { say "no 32-B epilogue Params on this tag -> version sweep"; exit 0; }
say "candidate: $HIT -> -G build"
sed "s|cutlass::epilogue::thread::LinearCombination<float, 1, float, float>|$HIT|" steps/b5_kernel.cu | sed '2a #include "cutlass/epilogue/thread/linear_combination_clamp.h"\n#include "cutlass/epilogue/thread/linear_combination_relu.h"' > $R/k.cu
nvcc -I$C/include -std=c++17 -arch=sm_86 -G -cubin -DLAYOUT_C=ColumnMajor -o $R/g.cubin $R/k.cu 2> $R/g.log
P=$(cuobjdump -elf $R/g.cubin | grep -A2 EIATTR_KPARAM_INFO | grep -o 'Size *: *0x[0-9a-f]*' | head -1 | grep -o '0x[0-9a-f]*')
say "-G Params=$P ($((P)) B)"
