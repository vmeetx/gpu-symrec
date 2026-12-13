# FEASIBILITY_MOON: GenNm across the CPU/GPU boundary

**Bounded goal:** decide, with evidence, whether the source names of GPU kernel arguments and params fields can be recovered from stripped binaries by propagating from the host API into the kernel, scored against dynamic ground truth, and produce a first measured result on cuBLAS.

Environment: WSL Ubuntu-22.04, RTX 3050 Laptop sm_86, driver 591.66, nvcc 12.6.85, cuBLAS/cuBLASLt 12.6.4.1, CUTLASS 53cf432.
Tags: **RAN** = executed. **INFERRED** = reasoning. Literature claims are **SKIMMED** (see LIT.md).
Reproduce Phase B: `bash ~/scout/moon/steps/run_all.sh` (439 s).

## Verdict
**Feasible, and easier at the boundary than expected.**
- On cuBLAS, the launched kernel's argument struct contains every host-API argument **verbatim**. A canary run therefore gives exact, dynamic name labels for most of the struct with no source and no DWARF.
- The open problem is the remaining **derived and hidden** words, and generalising beyond the kernels a canary can reach.

## Literature (LIT.md; 20 searches, 16 PDFs, all SKIMMED)
**Stop-gate not met.**
- Kerncap (AMD, 2026) and Record-Remix-Replay (2026) capture kernel-argument bytes, but only to replay launches.
- WarpGuard (2026) models the CPU→GPU launch boundary, but for control-flow attestation.
- CuLifter (MICRO'26) recovers types inside SASS.
- **Nobody found maps kernel-argument slots to host-API names against ground truth** (INFERRED; no DBLP or author-page sweep).

## B1: held-out labeller (RAN)
CUTLASS ex14 (Ampere TF32 tensor-op GEMM), frozen `label.py` (diff: size parameter only).

| | in-sample (00_basic_gemm) | held-out (14_tf32_tensorop) |
|---|---|---|
| Params | 0x170, 50 leaves | 0x170, 50 leaves; -G = -O3 size; 0 pad reads |
| fields read by -O3 | 33 | 31 |
| accuracy | 29/33 = 0.88 | **25/31 = 0.81** |
| majority ("stride") | 0.48 | 0.45 |

The two new misses are strides labelled "scalar" (an FP opcode near the stride's use). **Caveat:** ex14 shares `device::Gemm`'s Params schema, so this holds out the mainloop, not the struct schema.

## B2: sm_90 xmma signature (RAN)
`sm90_xmma_gemm_e4m3e5m2e4m3_..._tilesize128x128x128_..._kernel__5x_cublas`, from the 180th of 1,394 sm_90a cubins.
- **One param of 0x900 = 2,304 B** (CBANK_PARAM_SIZE 0x930), 73 distinct `c[0x0]` offsets.
- Unmangled name (no C++ types), only `.debug_frame`.

**Refutes "cuBLAS = names, not layouts" as a general rule.** Ampere `sgemm_largek` passes 17 flat typed arguments (scout E13). Hopper xmma passes one large untyped struct. B3 shows that even Ampere `ampere_sgemm` uses a struct.

## B3: canary tracing (RAN)
**Approach 1 worked: CUPTI driver-API callback on `cuLaunchKernel(Ex)`, plus `cuFuncGetParamInfo`.**
- Canaries: m=1237, n=1361, k=1489, lda=1499, ldb=1511, ldc=1523, alpha=3.25, beta=1.75.
- Both `cublasSgemm` and `cublasLtMatmul` launched **`ampere_sgemm_128x64_nn`, one 176-B struct (44 words)**.

| word offset | value | API name | kind |
|---|---|---|---|
| +0 / +8 | device ptr | A / B | copy |
| +16 | device ptr | C (Sgemm) / **D** (Lt) | copy (output) |
| +168 | device ptr | C (input) | copy |
| +24 (64-bit) | 5996 | lda·4 (bytes) | derived (element size) |
| +32 | 96704 | ldb·64 | derived (INFERRED formula) |
| +40 | 23984 | lda·16 | derived (INFERRED formula) |
| +48 (64-bit) | −290080 | ? | **hidden** |
| +88 / +92 | 1499 / 1511 | lda / ldb | copy |
| +96 / +100 | 1523 / 1523 | ldc / ldd(=ldc) | copy |
| +104 / +108 | 1237 / 1361 | m / n | copy |
| +112 / +128 | 1489 / 1489 | k (twice) | copy |
| +120 (Lt only) | device ptr | workspace | copy |
| +132 | 4864 | ? | **hidden** |
| +152 / +156 | 3.25 / 1.75 | alpha / beta | copy |

Matched: **11/11 API arguments verbatim** (15 word slots), plus 3 derived. 2 words hidden. The rest is 4 pointer high halves and 18 zero words.

**What it says about propagation difficulty:**
- Mostly a **trivial copy**, plus element-size × tile **derivations**. Only a small hidden residue remains (likely tile and iteration math).
- The hard part isn't the boundary itself. It's three things:
  1. kernels that canaries can't reach or whose selection varies with shape
  2. the derived and hidden residue
  3. turning per-kernel canary labels into a model that names slots in **un-traced** kernels from their SASS use (the GenNm part)

Not done:
- Only 1 shape, so only 1 kernel was exercised.
- A different kernel (split-k, tensor-op, sm_90 xmma) wasn't covered: no Hopper GPU here.

## Recommended framing (3 sentences for an email to Lin Tan)
GenNm propagates names along the call graph, and I think the CUDA launch site is a call edge nobody has used yet: on cuBLAS, a canary run shows that all 11 host-API arguments of `cublasSgemm` land verbatim in the launched kernel's 176-byte argument struct. That gives dynamic, exact ground-truth names for closed GPU libraries without source or DWARF, and CUTLASS -G/-O3 builds give paired struct layouts, where a simple use-based labeller already reaches 0.81 role accuracy held out. I'd like to explore whether a GenNm/ReSym-style model can extend these labels to the kernels and struct fields a canary can't reach, starting with Hopper xmma kernels, which take a single 2.3 KB parameter struct.

## Next steps needing an H100 or an HF token
1. **H100:** run canary.cu there so cuBLAS selects sm_90 xmma kernels, and map their 2,304-B struct (B2 found the struct; mapping needs a Hopper GPU).
2. **H100 + HF access token**: fine-tune a ReSym/GenNm-style model on (SASS use slice → slot name) pairs, using CUTLASS -G labels plus cuBLAS canary labels. The StarCoderBase tokenizer is gated; training was ruled out here anyway.
3. **Laptop (no blocker):**
   - shape sweep of canaries (selects other Ampere kernels: split-k, tensor-op)
   - Conv2d CUTLASS as a different-schema held-out test
