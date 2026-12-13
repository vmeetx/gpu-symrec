# HANDOFF: Moonshot "GenNm across the CPU/GPU boundary"

1. **Goal.** Decide whether the names of GPU kernel arguments and params fields can be recovered from stripped binaries by propagating from the host API, scored against dynamic ground truth, with a first measured result on cuBLAS.

2. **State.**
   - Done: Phase A (LIT.md; stop-gate not met), B1, B2, B3, C (FEASIBILITY_MOON.md).
   - Not started, deliberately: Phase D and everything under "Opens up".

3. **Key numbers.**
   - **B1** held-out role accuracy is 25/31 = 0.81, against 0.88 in-sample and a 0.45 majority baseline. This holds out the mainloop only, since the Params schema is the same.
   - **B2:** sm_90 xmma GEMM takes one 0x900 = 2,304 B param, with 73 offsets read.
   - **B3:** `ampere_sgemm_128x64_nn` takes a 176-B struct. All 11/11 cuBLAS API args appear in it verbatim, plus 3 derived words; 2 words are hidden.

4. **Environment.**
   - WSL Ubuntu-22.04, RTX 3050 sm_86, driver 591.66, nvcc 12.6.85 (`/usr/local/cuda/bin`), cuBLAS 12.6.4.1, CUTLASS 53cf432 (`~/scout/sass/cutlass`).
   - venv `~/scout/moon/venv` (pyelftools 0.31, pypdf 4.3.1).
   - CUPTI is in the main CUDA tree, not `extras/`.
   - Reproduce B: `bash ~/scout/moon/steps/run_all.sh` (439 s).
   - Run WSL steps only via script files; inline quoting breaks.

5. **Blockers / needed from you.**
   - **Hopper GPU (H100):** needed to make cuBLAS launch xmma kernels and canary-map the 2.3 KB struct.
   - **HF token** (gated StarCoderBase) plus an H100: needed for any model step.
   - **Literature:** DBLP and author pages are unswept; all papers are SKIMMED only.

**Update 2026-12-11.** B4 shape sweep done (LOGBOOK E14–E15, WAKEUP.md):
- 6 kernels across 5 shapes; every API argument is verbatim in at least one launch per call.
- Split-K spreads the arguments across gemm → splitKreduce.
- fp16 runs a CUTLASS kernel with A/B and m/n swapped.

The new next action is to label that CUTLASS-in-cuBLAS kernel via a -G build. `run_all.sh` now includes B4.

**Update 2 (B5, LOGBOOK E16–E18).** That kernel is now labelled: 23/23 canary words land on the predicted DWARF field (swap rule), given one 8-B epilogue gap at offset 256 (20/23 without it). Both CUTLASS head and v3.5.1 give 368 B against cuBLAS's 360 B.

Next action: bisect CUTLASS release tags (3.0–3.5) for one that builds exactly 360 B. That removes the fitted gap and dates cuBLAS's CUTLASS. Then repeat on 2–3 other `cutlass_*` kernels that cuBLAS selects (int8, bf16). `run_all.sh` now includes B5; `~/scout/moon/cutlass-3.5.1` is a shallow tag clone.

**Update 3 (B6–B7, E19–E23).** The bisect is not needed. `GemmUniversal` with `LinearCombinationRelu<float,1,float,float>` (CUTLASS head 53cf432) builds exactly 360 B and scores **23/23 unfitted**. The ReLU threshold is NaN.
- 90-word coverage: canary 37, derived 16, constant 13, zero 24.
- `run_all.sh` now runs B1–B7. All earlier numbers reproduced (E19); B6/B7 were run separately, not yet through `run_all.sh`.
- Next: repeat on another `cutlass_*` kernel that cuBLAS picks (bf16 or int8).

6. **Next action (superseded by the update above).** A canary shape sweep on the laptop: 5 shapes (tiny m, transposes, k ≫ m for split-k, fp16 via cublasGemmEx) through the same `canary.cu`. It tests whether "API args land verbatim" holds across the different kernels cuBLAS selects. That's the claim the whole framing rests on, and B3 covered only one kernel.

7. **Pointers.**
   - LOGBOOK: E5 (stop-gate), E7 (B1), E10 (B2), E12 (B3 table), E13 (repro).
   - Files: `raw/B3/match_words.txt`, `raw/B3/dump.tsv`, `raw/B1/label_table.tsv`, `raw/B2/SUMMARY.txt`; papers in `$SCOUT_OUT/papers/moon/` plus `papers.csv`.
