// B5: rebuild the CUTLASS instance cuBLAS ships as cutlass_75_tensorop_s1688gemm_f16_128x256_nn_align1
// (CUTLASS library naming: sm75 tensor op, f32 accum "s", mma 16x8x8, f16 inputs, tile 128x256, A/B column-major, align 1).
// LAYOUT_C is set by the driver script (column- vs row-major C; only affects iterator params).
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/epilogue/thread/linear_combination.h"
using Gemm = cutlass::gemm::device::GemmUniversal<
    cutlass::half_t, cutlass::layout::ColumnMajor, cutlass::half_t, cutlass::layout::ColumnMajor,
    float, cutlass::layout::LAYOUT_C, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<128, 256, 32>, cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 8>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, 2, 1, 1>;
template __global__ void cutlass::Kernel2<Gemm::GemmKernel>(Gemm::GemmKernel::Params);
