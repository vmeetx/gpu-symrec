# Findings

**Tags.** RAN = produced by a script in `steps/` and reproduced by `run_all.sh`. INFERRED = reasoning on top of RAN output.

**Citations.** SASS E<n> and MOON E<n> refer to the two parts of [LOGBOOK.md](LOGBOOK.md).

## SASS feasibility (part 1)

1. **RAN** (SASS E7, E11): CUTLASS 00_basic_gemm has a 0x170 = 368 B `Params` in both the -G and -O3 builds. One DWARF struct of that size covers all 53 parameter reads in the -O3 kernel, with 0 reads into padding.
2. **RAN** (SASS E8): 2c is a PARTIAL-YES. The struct layout transfers from the -G build to the -O3 build; instruction sequences do not.
3. **RAN** (SASS E9, E11): the rule labeler scores 29/33 = 0.88, against a majority baseline of 0.48. It was tuned on this kernel, so this is in-sample.
4. **RAN** (SASS E13): the cuBLASLt kernel `sgemm_largek_lds64<…>` takes 17 flat parameters (CBANK_PARAM_SIZE 0x60 = 96 B).

## Moonshot (part 2)

5. **RAN** (MOON E7): the frozen labeler scores 25/31 = 0.81 on held-out CUTLASS ex14, against a majority of 0.45.
   - **INFERRED:** the Params schema is shared with S2, so this holds out the mainloop, not the struct schema.
6. **RAN** (MOON E10): the sm_90a cuBLASLt cubin has 78 `sm90_xmma_gemm` kernels. One of them takes a single 0x900 = 2,304 B parameter, reads 73 distinct offsets, and has an unmangled name.
7. **RAN** (MOON E12): canaries captured with a CUPTI callback on `cuLaunchKernel` show `ampere_sgemm_128x64_nn` (176 B) holding all 11 cublasSgemm arguments verbatim. The Lt path differs only in having D at +16 and the workspace at +120.
8. **RAN** (MOON E15): the 5-shape sweep hits 6 distinct kernels.
   - base and tn score 11/11.
   - tinym and splitk each make two launches: the GEMM scores 8/11 and `cublasLt::splitKreduce_kernel` (19 flat typed params) scores 6/11. Together they cover 11/11.
   - fp16 runs the CUTLASS kernel `cutlass_75_tensorop_s1688gemm_f16_128x256_nn_align1` (360 B), scoring 10/11.
9. **INFERRED** (MOON E15): the ampere_sgemm hidden word at +48 equals −(ldb·4·X − 32). The formula is fitted from 4 points.
10. **RAN** (MOON E17, E18): rebuilding with `LinearCombination` (CUTLASS head and v3.5.1, C in either layout) always gives 368 B. Unfitted score: 20/23. Adding one fitted 8-B gap at +256 gives 23/23.
11. **RAN** (MOON E21): `LinearCombination` with any ScaleType is 40 B. Clamp, GELU, Sigmoid, Silu, HardSwish and Relu0 are 24 B. **`LinearCombinationRelu<float,1,float,float>` is 32 B, and the full `GemmUniversal` with it builds to exactly 0x168 = 360 B** on head 53cf432.
12. **RAN** (MOON E23): **23/23 canary words land on the predicted DWARF field, with no fitting and 0 padding hits.**
    - The mapping is cuBLAS A→`ptr_B`, B→`ptr_A`, C→`ptr_C` and `ptr_D`, m→`problem_size[1]`, n→`problem_size[0]`, lda→`params_B.stride_`, ldb→`params_A.stride_`.
    - The same kernel is chosen for all 3 fp16 shapes.
13. **RAN** (MOON E23): the 90 words of the 360-B struct break down as follows.

    | Class | Words |
    |---|---|
    | Canary-matched (includes the high halves of 64-bit values) | 37 |
    | Derived from shape | 16 |
    | Constant | 13 |
    | Zero | 24 |

    - Derived: grid_tiled_shape, batch_count (serial split-K slices), gemm_k_size, the semaphore pointer, and the C/D iterator increments.
    - Constant: swizzle_log_tile = 3, inc_advance = 0x40, sign-extension and pointer high words, and **threshold = 0xffffffff (NaN)**.
14. **INFERRED** (MOON E23): cuBLAS reuses a ReLU-epilogue kernel for a plain GEMM by passing threshold = NaN. CUTLASS's `set_k_partition` uses the same value to make the ReLU a no-op (MOON E26).
15. **RAN** (MOON E26): one padding word (+260) changes between runs of the same call. **INFERRED:** it is uninitialised host memory. It is redacted in all shipped outputs.
16. **INFERRED** (MOON E15): GPU launch sequences (gemm → reduce) act as call edges for GenNm-style name propagation.

## Hopper (H100, CUDA 12.8, cuBLAS 12.8.3)

17. **INFERRED** (MOON E24, E27): canaries can change kernel selection.
    - Odd values (m=1237, lda=1499, …) give strides that are not multiples of 16 bytes. With them, no sm90 kernel ran.
    - With multiples of 16, the TF32 call ran an sm90 kernel; the odd TF32 control fell back to a CUTLASS sm80 kernel.
    - The two calls also differ in dimensions, so this supports the alignment explanation without proving it.
18. **RAN** (MOON E28): run 1 is verified against its raw output. Every call reaches 11/11 over its kernels.
    - Odd fp32 calls launch two sm80 kernels (main and split-K) with identical 752 B arguments, each 11/11 alone. The earlier "1,504 B" was their sum.
    - fp16 launches a 360 B CUTLASS kernel (8/11) plus `splitKreduce` (6/11). Its tile is 256x128, so it is not the laptop's 128x256 kernel.
19. **RAN** (MOON E27): aligned TF32 runs `sm90_xmma_gemm_f32f32_tf32f32_…_tilesize64x128x32`, with one 2,304 B parameter and 11/11 arguments verbatim. The size matches the prediction from the static scan (#6).
20. **RAN** (MOON E27): offsets within that struct, from a single capture.

    | Argument | Offsets (bytes) |
    |---|---|
    | m / n / k | +16, +1108 / +20 / +24 |
    | alpha / beta | +208 / +1088 |
    | A | +232, +1216 |
    | B | +240, +1280 |
    | C | +664, +688, +1344, +1408, +1792, +1856 |
    | lda | +776, +824 |
    | ldb | +784, +848 |
    | ldc | +792, +800, +872, +896 |

    Of its 576 words, 42 are canary (including both halves of 8-byte values), 320 zero and 214 other.
21. **INFERRED** (MOON E27): from +1216 the struct holds TMA descriptors. Repeating 64-byte blocks contain a pointer, dimensions minus one, and strides in 16-byte units, which would explain the alignment requirement.
22. **RAN** (MOON E27): aligned fp16 and bf16 succeeded and launched one kernel each, but the kernel handle could not be decoded. Their kernels are unknown. **INFERRED** (MOON E29): the handle is a `CUkernel`, which bundle v3 handles.
