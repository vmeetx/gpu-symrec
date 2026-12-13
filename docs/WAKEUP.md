# Wake-up note (2026-12-11)

## What went wrong
- A system-wide `apt install` of PDF tools was refused (it also breaks your venv-only rule). Switched to pypdf in the venv.
- Shell quoting from Windows into WSL broke about 6 commands, so every WSL step now runs from a script file.
- My guesses were wrong twice:
  - Ampere sgemm takes a 176-B struct, not flat arguments.
  - Hopper xmma kernels sit deep in the library (the 180th sm_90a cubin), not near the front.
- The first B2 attempt picked a helper kernel instead of a GEMM.

## Interesting / crazy finds
1. **In the fp32 calls, cuBLAS copies every API argument into the kernel arguments verbatim.** All 11 appear for the base, transposed and Lt calls; in the fp16 call, ldc appears only as multiples. So canaries give exact name labels for a closed library with no source.
2. **Names spread across a sequence of launches.** For small m and for split-K, cuBLAS launches a GEMM kernel and then `splitKreduce`. The GEMM gets A, B, k, lda, ldb; the reduce gets alpha, beta, C, ldc. Neither has all 11, but together they do. That's literally a host-side call graph, which is GenNm's home turf.
3. **cuBLAS ships CUTLASS kernels.** The fp16 call runs `cutlass_75_tensorop_s1688gemm…` (360-B Params). Building that same template with -G should give exact field names (untested).
4. **It swaps operands.** That CUTLASS kernel stores n, m, k and B before A, because cuBLAS turns column-major into row-major by swapping. Copying CUTLASS's own field names over directly would label A as B and m as n.
5. **A "hidden" word is just maths.** +48 equals −(ldb·4·X − 32) in all 4 shapes (formula fitted, not proven).
6. **Hopper xmma GEMMs take one 2,304-B struct** with no types in their names, about 13× bigger than the Ampere struct.

7. **The CUTLASS kernel inside cuBLAS can now be labelled (B5).** I rebuilt its template with -G and joined the DWARF field names to the fp16 canary words.
   - Offsets 0–252 match field for field. The A↔B and m↔n swap is confirmed: cuBLAS's B sits in CUTLASS's `ptr_A`.
   - From offset 256 on, cuBLAS sits 8 B earlier, because its epilogue params have one pointer fewer.
   - Score: 23/23 words labelled correctly with that one gap, 20/23 without it.
   - Neither CUTLASS head nor v3.5.1 gives the exact 360 B, so which CUTLASS version cuBLAS was built from is still unknown.
   - Caveat: the gap position was fitted to the same data it's scored on.

8. **Gap closed without fitting (B6–B7): 23/23 unfitted.** The 8 B was the epilogue, not the CUTLASS version. cuBLAS's fp16 kernel is a **ReLU-epilogue** CUTLASS instance, and cuBLAS switches ReLU off by passing **threshold = NaN**. Coverage of the 90 words: 37 canary, 16 derived from shape, 13 constant, 24 zero. One padding word carries uninitialised host bytes.

## Probes done (2)
- **B4 shape sweep (5 shapes):** 6 kernels. Every API argument is recovered verbatim in at least one launch of the same call, except ldc in the fp16 call (multiples only).
- **Hidden-word probe:** +48 solved (the formula above). +132 changes with lda but is still unexplained.

## Things that can be done, and feasibility
| Direction | Feasible? | Cost |
|---|---|---|
| Canary-labelled benchmark: sweep about 50 shapes and dtypes and harvest (kernel, slot) → API name | **Yes, laptop** | hours |
| Label the CUTLASS kernels inside cuBLAS | **Done for one kernel (B5): 23/23** | next: bisect CUTLASS tags for the exact 360 B, then try 2–3 more cutlass_* kernels |
| GenNm over the launch sequence: treat gemm→reduce as call edges and propagate names | **Plausible** | needs data from row 1 first |
| Map the 2.3-KB Hopper xmma struct with canaries | **Needs an H100** | 1 hour on an H100 |
| Train a ReSym/GenNm-style namer on these labels | **Needs an H100 + HF token** | days |

Details: `LOGBOOK.md` E14–E15, `raw/B4/`.
