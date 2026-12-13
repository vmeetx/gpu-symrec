# LOGBOOK (merged, content untouched)

Part 1 = SASS feasibility scout (entries cited as SASS E<n>); Part 2 = moonshot (cited as MOON E<n>).

# Part 1: SASS feasibility
# LOGBOOK: ReSym for SASS feasibility scout

Env: WSL Ubuntu-22.04, RTX 3050 Laptop (sm_86), driver 591.66, nvcc 12.6 (/usr/local/cuda/bin), CUTLASS 53cf432 (2026-12-08, depth-1 clone).
All dates 2026-12-10, times UTC.

## E1 · 17:24 · 1 prior-art
Tried:    spawned read-only subagent, ≤10 searches, ≤12-row table + use cases
Expected: decompilers/disassemblers and LLM-on-PTX work exist; no scored symbol recovery on stripped SASS
Got:      pending (runs in background)
Status:   INFERRED
Means:    verdict gates the rest; step 2 runs in parallel because it's cheap

## E2 · 17:25 · 2a build
Tried:    nvcc -arch=sm_86 -G -cubin cutlass/examples/00_basic_gemm/basic_gemm.cu (-Icutlass/include -Icutlass/tools/util/include)
Expected: builds in ~1 min, cubin with .debug_info
Got:      fatal error: helper.h: No such file or directory (basic_gemm.cu:62)
Status:   RAN-FAILED
Means:    none; include path missing (helper.h is in examples/common). Retry 1 of 2 with -Icutlass/examples/common

## E3 · 17:31 · 1 prior-art (result for E1)
Tried:    read subagent table; verified CuLifter 2604.27486 and CuAsmRL 2501.08071 via the arXiv API
Expected: (from E1) tooling exists, no scored symbol recovery
Got:      10 rows. Closest is CuLifter (SASS→typed LLVM IR, 11,977 kernels, scored by execution). No names/layouts vs ground truth found. S2 returned 429; no WebSearch
Status:   RAN-OK
Means:    gap open for names and param layouts; types are partly claimed by CuLifter. Continue to step 2

## E4 · 17:29 · 2a build (retry of E2)
Tried:    same nvcc, plus -Icutlass/examples/common; -G and -O3 -lineinfo, -cubin
Expected: both build; -G has .debug_info with locals; -O3 has line info only
Got:      -G: 10 s, 6,955,360 B, sections .debug_info/.debug_loc/.debug_abbrev/.debug_line. -O3: 4 s, 279,392 B, only .debug_line/.debug_frame/.debug_str (no .debug_info). SASS 170,726 vs 5,201 lines
Status:   RAN-OK
Means:    names/types/locations exist only in -G; -O3 labels must come from mapping -G→-O3 (2c)

## E5 · 17:31 · 1 prior-art note
Tried:    logged closest prior art: CuLifter, arxiv.org/abs/2604.27486 (MICRO'26)
Expected: n/a (record)
Got:      CuLifter recovers register TYPES (SASS→LLVM IR), scored by EXECUTION correctness on 11,977 kernels. Ours: field NAMES + param LAYOUT, scored against DWARF
Status:   RAN-OK
Means:    differentiate on names/layout plus ground truth; CuLifter's typed IR is a possible input feature, not a competitor

## E6 · 17:33 · 2b params (logged after the run; Expected written from memory)
Tried:    split CUTLASS Kernel<Gemm> SASS + nv.info from both builds; grep c[0x0] operands
Expected: one Params arg; -G reads fields directly from c[0x0] like -O3
Got:      both: KPARAM_INFO 1 param, size 0x170 (368 B). -O3: 55 unique c[0x0] offsets (53 in params range 0x160–0x2cf, plus 0x28 stack, 0x118 global descriptor), 392 insns. -G: 7 c[0x0] reads, none of them fields; params copied by loop `LDC R2, c[0x0][R2+0x160]`
Status:   RAN-OK
Means:    SURPRISE. -G gives no per-field instructions to align, so instruction-level label transfer is impossible

## E7 · 17:40 · 2b DWARF ground truth (3 fixes)
Tried:    pyelftools flatten of the 0x170 struct from -G .debug_info
Expected: struct named Params, 30–60 leaves
Got:      fix 1: CUDA reloc type 2 unsupported → relocate_dwarf_sections=False. fix 2: no struct named "Params" (DW_AT_name is mangled Gemm<…>::Params) → select by size. fix 3: member_location is DW_OP_plus_uconst; arrays need subrange. Final: 50 leaves = 12 pointer, 24 stride, 12 dim, 2 scalar
Status:   RAN-OK
Means:    full field names + types for every offset; this is the label source

## E8 · 17:45 · 2c CHECKPOINT
Tried:    map each -O3 params offset to the DWARF leaf containing it
Expected: most reads land on field starts; a few unexplained
Got:      53/53 offsets land on a DWARF field, 0 padding reads; 33/50 fields read by -O3 (17 never read: inc_next C/D etc.)
Status:   RAN-OK
Means:    2c = PARTIAL-YES: layout transfers (same 368 B Params, offset→field exact); instruction level doesn't (-G copies to local)

## E9 · 17:50 · 2d baseline (3 rule versions; tuned on this kernel)
Tried:    label.py v1 opcode-only, v2 + one-hop def-use, v3 pointer = deref/null-check
Expected: ~0.6–0.7
Got:      v1 16/33=0.48 (= majority "stride" 0.48); v2 13/33=0.39 (pointer swallowed strides); v3 29/33=0.88. Misses: ptr_A, ptr_B (add-only), swizzle_log_tile (shift), gemm_k_size (UIMAD)
Status:   RAN-OK
Means:    0.88 is an UPPER bound: rules tuned on the scored kernel. Needs a held-out template family

## E10 · 17:33 · 2 driver (steps/step2.sh, clean rerun from scratch into raw/step2/)
Tried:    bash steps/step2.sh (build both, dump, DWARF GT picked by size + member-offset coverage, label.py v3)
Expected: same as E6–E9: 368 B, 1 param, 0 pad reads, 1 Params candidate covers all reads, 29/33
Got:      (below, E11)
Status:   pending
Means:    reproducibility check of the whole of step 2

## E11 · 17:36 · 2 driver result (for E10)
Tried:    bash steps/step2.sh, exit 0, one run
Expected: see E10
Got:      -G 16 s / -O3 5 s; size 0x170 both; 1 DWARF struct of 0x170 B covers all 53 -O3 reads; 50 leaves; pad_reads=0; 29/33=0.88 vs majority 0.48; misses swizzle_log_tile, ptr_A, ptr_B, gemm_k_size. nvcc version string printed "V V V12.6.85" (grep matched "V" 3×; cosmetic, fixed in the script)
Status:   RAN-OK
Means:    step 2 fully reproducible with one command; 2c PARTIAL-YES stands

## E12 · 17:37 · 3 cuBLASLt target (steps/step3.sh)
Tried:    cuobjdump -lelf libcublasLt.so (count sm_86), -xelf sm_86 cubins until one has a kernel named *gemm*, dump only that kernel
Expected: hundreds of sm_86 cubins; kernel names survive (dynsym/mangled); one params struct of 400–700 B, 60–150 offsets read; no .debug_info
Got:      (below, E13)
Status:   pending
Means:    is cuBLAS shaped like CUTLASS (one big Params) so the labeler transfers?

## E13 · 17:40 · 3 result (for E12; 1 retry: relative SUMMARY path broke after cd, made absolute)
Tried:    bash steps/step3.sh
Expected: see E12
Got:      2,993 ELFs, 102 sm_86; 3rd sm_86 cubin had 8 gemm kernels. Picked sgemm_largek_lds64<1,1,5,5,4,4,4,34>: 17 params, CBANK_PARAM_SIZE 0x60 (96 B), 26 unique c[0x0] offsets, 63 insns, 901 SASS lines. Only .debug_frame. 38 symtab entries, 8 FUNC; mangled name gives every param TYPE (float*, const float*, int×6, float×2, int*…)
Status:   RAN-OK
Means:    SURPRISE: this kernel has no params struct (flat 17 args), and types survive in the symbol. Task shifts to NAMES of known-type args, not layout. One kernel only; cuBLASLt's CUTLASS-derived kernels not yet checked

## E14 · 17:41 · reproduce (steps/run_all.sh)
Tried:    bash steps/run_all.sh (step2 + step3 from clean raw/)
Expected: both exit 0; step2 SUMMARY identical numbers to E11; step3 identical to E13
Got:      (below, E15)
Status:   pending
Means:    one-command reproducibility

## E15 · 17:43 · reproduce result (for E14)
Tried:    bash steps/run_all.sh after rm -rf raw/step2 raw/step3
Expected: see E14
Got:      exit 0, 30 s total; step2 numbers identical to E11 (0x170, 53 reads, pad 0, 29/33); step3 identical to E13 (17 params, 0x60). Deleted dead find368.py
Status:   RAN-OK
Means:    scout reproducible from one command

---

### Could work
- Offset→field labels from -G DWARF onto -O3 SASS (E8). Confirm: repeat step2 on a 2nd CUTLASS family (e.g. 14_ampere_tf32_tensorop_gemm) and check pad_reads=0.
- Use-based role labels already beat majority by 40 pts (E9). Confirm: freeze label.py v3, score on the 2nd family without changes (held-out).
- cuBLAS arg NAMES from mangled TYPES + usage (E13): types are free, so only names need predicting. Confirm: name the 17 args of sgemm_largek_lds64 by hand from usage, compare with cuBLAS's public sgemm signature (m, n, k, alpha, lda…).

### Opens up
- Flat-arg kernels in cuBLAS keep full C++ types in the symbol, so a type-recovery benchmark could be scored from symbols alone, no DWARF (E13).
- -O3 reads only 33/50 Params fields; the unread 17 are a free "dead field" signal (which fields a kernel variant actually uses) (E8).
- Same offset→field method should work for cuDNN / CUTLASS-derived kernels inside cuBLASLt, if they take Params structs (E13, unchecked).
- -G copies Params byte-wise into local memory (E6); a -G build is a cheap layout oracle even when -O3 hides everything.

### Dead ends
- Instruction-level label transfer -G→-O3: -G never reads fields from c[0x0] (7 driver loads, params copied by indexed LDC loop) (E6).
- Ground truth from the -O3 cubin itself: no .debug_info even with -lineinfo (E4).
- Selecting Params by DWARF name: the name is the mangled Gemm<…>::Params; select by size + member-offset coverage (E7).
- pyelftools with DWARF relocation on cubins: CUDA reloc type 2 unsupported; use relocate_dwarf_sections=False (E7).

# Part 2: Moonshot
# LOGBOOK: Moonshot "GenNm across the CPU/GPU boundary"

Env: WSL Ubuntu-22.04, RTX 3050 Laptop sm_86, driver 591.66, nvcc 12.6.85, CUTLASS 53cf432 (reused from ~/scout/sass). Date 2026-12-10, times UTC.
Inputs read first: ~/scout/sass/HANDOFF.md and FEASIBILITY.md (2c PARTIAL-YES; baseline 29/33 in-sample; cuBLASLt sgemm_largek_lds64 = 17 flat args, 96 B).

## E1 · 17:50 · A search
Tried:    bash steps/stepA.sh (11 arXiv queries + 1 id_list of 5 known IDs + 2 Semantic Scholar queries = 14 searches)
Expected: 100–150 unique hits; ≤ 25 relevant; 2611.24437 and 2609.11356 resolve to SASS dissection papers; nothing on host→device name propagation
Got:      (E2)
Status:   pending
Means:    candidate list for downloads

## E2 · 17:52 · A search result (for E1)
Tried:    steps/stepA.sh
Expected: see E1
Got:      14 searches, 62 unique hits, 48 keyword-shortlisted; 2611.24437 = SASS control-code dissection, 2609.11356 = tensor-core bitwise reconstruction; S2 queries returned no rows
Status:   RAN-OK
Means:    closest group is SASS tooling and security; no naming work in top hits

## E3 · 17:55 · A follow-up searches (stepA2.py, 6 queries; total 20)
Tried:    JNI/FFI, launch capture, dynamic type inference, VarBERT title, cuBLAS RE, PTX LLM
Expected: one cross-language paper; maybe a launch interceptor
Got:      Record-Remix-Replay (records kernel args), WarpGuard-attest (CPU-GPU CFA), PTXBench; VarBERT not on arXiv; JNI query weak (JANUS from round 1 covers it)
Status:   RAN-OK
Means:    launch-arg capture is established tooling; nobody names the slots

## E4 · 17:58 · A downloads + text (stepA3.sh; 2 failures)
Tried:    15 PDFs to $SCOUT_OUT\papers\moon, text extraction, grep limitations + gate terms
Expected: all 15 download; gate hits only in capture/attestation papers
Got:      15/15 downloaded (300 KB–2.8 MB). Fail 1: system `apt install poppler-utils` refused (no system-wide installs) → pypdf in venv. Fail 2: my edit missed one line, still calling pdftotext → fixed. Gate hits: warpguard_attest 4, kerncap 4, record_remix_replay 1, gennm 1 (false positive)
Status:   RAN-OK
Means:    all gate hits are arg BYTE capture or control flow, not names

## E5 · 18:02 · A CHECKPOINT (stop gate)
Tried:    read gate contexts + abstracts + limitation passages (SKIMMED level)
Expected: gate not met
Got:      Kerncap/RRR capture kernel-arg bytes for replay; WarpGuard logs cudaLaunchKernel callsites for CFA; nobody maps slots to host-API names with ground truth
Status:   INFERRED (20 searches, SKIMMED only, no DBLP/author pages)
Means:    STOP-A NOT triggered → continue to Phase B. Framing 1 ("launch sites are call edges") ranked first

## E6 · 18:05 · B1 held-out (steps/stepB1.sh)
Tried:    frozen label.py (only 0x170 → PSIZE from KPARAM_INFO) on CUTLASS ex14 TF32 tensor-op GEMM, -G vs -O3
Expected: Params size equal across builds, 0 pad reads; accuracy drops to 0.6–0.75 (tensor-op uses ldmatrix/cp.async addressing and different epilogue); majority ~0.45
Got:      (E7)
Status:   pending
Means:    is 0.88 real or overfit?

## E7 · 18:08 · B1 result (for E6)
Tried:    bash steps/stepB1.sh, exit 0, one run; label.py diff = 5 lines (size param only)
Expected: see E6
Got:      -G 17 s / -O3 5 s; Params 0x170 both; 1 DWARF struct covers all 53 reads; pad 0; 31/50 fields read; **25/31 = 0.81** (majority 14/31 = 0.45). Same 4 misses as in-sample plus 2 strides → scalar (FP opcode near stride use)
Status:   RAN-OK
Means:    drop of 7 pts held-out; but ex14 shares device::Gemm's Params SCHEMA (same 50 leaves), so this held out the mainloop, not the struct. A different schema (Conv, grouped) is the real test

## E8 · 18:09 · B2 sm_90 xmma signature (steps/stepB2.sh)
Tried:    cuobjdump -lelf, extract sm_90 cubins until a kernel name contains xmma, read its nv.info
Expected: sm_90 xmma kernels take ONE large params struct (xmma::Params, 500–1000 B), unlike sgemm_largek's 17 flat args
Got:      (E9)
Status:   pending
Means:    confirms/refutes "cuBLAS = names, not layouts"

## E9 · 18:12 · B2 attempt 1 failed + probe
Tried:    stepB2.sh (first 40 sm_90/sm_90a cubins); then strings probe on the library
Expected: xmma kernel in first 40
Got:      2,993 ELFs: 257 sm_90, 1,394 sm_90a; no xmma in first 40. Probe: 15,868 'xmma' strings; names are UNMANGLED (e.g. sm90_xmma_gemm_e4m3e5m2..._tilesize128x160x128_..._kernel__5x_cublas); 0 mangled sm90 names
Status:   RAN-FAILED (search order, not tooling)
Means:    unmangled → no C++ param types in xmma symbols (unlike sgemm_largek). Retry 1: scan sm_90a cubins with a byte-grep for sm90_xmma, cap 400

## E10 · 18:16 · B2 result (retry 1 picked a helper, retry 2 prefers sm90_xmma_gemm)
Tried:    stepB2.sh ×2 more. Retry 1 found the 180th sm_90a cubin (79 xmma kernels) but picked xmma::cuda_reorder_awq_weight (1 param, 0x18 B struct); retry 2 prefers sm90_xmma_gemm (78 in that cubin)
Expected: one big struct 500–1000 B
Got:      sm90_xmma_gemm_e4m3e5m2e4m3_..._tilesize128x128x128_..._bias_f16_execute_segment_k_off_kernel__5x_cublas: **1 param at offset 0x30, size 0x900 (2,304 B)**; CBANK_PARAM_SIZE 0x930; 73 unique c[0x0] offsets, 189 insns, 9,717 SASS lines; only .debug_frame; unmangled name (no types)
Status:   RAN-OK
Means:    REFUTES "cuBLAS = names, not layouts" as a general rule. Ampere sgemm_largek = 17 flat typed args; Hopper xmma = one 2.3 KB untyped struct. Both problems exist in one library

## E11 · 18:20 · B3 canary tracing, approach 1 = CUPTI driver callback (steps/stepB3.sh)
Tried:    canary.cu calls cublasSgemm + one cublasLtMatmul (m=1237 n=1361 k=1489, lda=1499 ldb=1511 ldc=1523, alpha=3.25 beta=1.75); CUPTI callback on cuLaunchKernel/Ex dumps each kernel's param bytes via cuFuncGetParamInfo; match.py matches values to API arg names
Expected: CUPTI works on WSL; Sgemm kernel has flat args with m,n,k,lda,ldb,ldc,alpha,beta,A,B,C verbatim (≥ 9/11 matched), plus unmatched split-k/workspace/tile counts; the Lt kernel takes a struct where dims appear inside at fixed offsets
Got:      (E12)
Status:   pending
Means:    is host→device propagation a copy, a derivation, or hidden?

## E12 · 18:31 · B3 result (approach 1 CUPTI; 1 retry: duplicate meta header + CUPTI path)
Tried:    bash steps/stepB3.sh; then match.py --words
Expected: see E11 (flat args for sgemm, struct for Lt)
Got:      CUPTI callbacks work on WSL; 2 launches, 0 undecoded. BOTH APIs launch ampere_sgemm_128x64_nn with ONE 176-B struct (44 words). All 11 API args found verbatim: A+0, B+8, C+16(out)/+168(in), lda+88, ldb+92, ldc+96 & +100, m+104, n+108, k+112 & +128, alpha+152, beta+156. Lt run differs only: +16 = D, +120 = workspace. Unmatched: +24=5996 (=lda·4), +32=96704 (=ldb·64), +40=23984 (=lda·16), +48 = int64 −290080 (unexplained), +132=4864 (unexplained), 4 pointer high halves, 18 zero words
Status:   RAN-OK
Means:    propagation here is mostly a COPY (11/11 API args verbatim, 15 of 44 words) plus simple element-size×tile derivations (3); only 2 words hidden. Expectation of flat args was WRONG: struct even for SIMT sgemm

## E13 · 18:40 · reproduce Phase B (steps/run_all.sh)
Tried:    bash steps/run_all.sh from clean raw/B1..B3
Expected: identical numbers to E7, E10, E12; ~8 min (B2 scans 180 cubins)
Got:      exit 0, 439 s; B1 25/31 = 0.81; B2 1 param 0x900; B3 2 launches, ampere_sgemm_128x64_nn 176 B both
Status:   RAN-OK
Means:    Phase B reproducible from one command

## E14 · 2026-12-11 · B4 canary shape sweep (steps/stepB4.sh; canary.cu now takes a shape; match.py reads canaries from the dump)
Tried:    5 shapes: base, tinym (m=37), tn (A transposed), splitk (m=61 n=67 k=40009), fp16 (GemmEx 16F→32F); B3 rerun first to rebuild canary
Expected: ≥ 3 distinct kernels; api_verbatim ≥ 10/11 on all; splitk adds a 2nd (reduce) kernel whose args name C + workspace but not lda/ldb; fp16 picks a tensor-op kernel with a different struct size
Got:      (E15)
Status:   pending
Means:    does "API args land verbatim" generalise beyond one kernel?

## E15 · 2026-12-11 · B4 result (for E14) + 2 probes on its output
Tried:    stepB3.sh (rebuild) + stepB4.sh, both exit 0, ~4 s; then read words files for fp16 and hidden words
Expected: see E14
Got:      6 distinct kernels. base/tn: 11/11 (ampere_sgemm_128x64_nn/_tn). tinym AND splitk: TWO launches each, ampere_sgemm_{32x128,64x64}_nn 8/11 (missing alpha, beta, ldc) + cublasLt::splitKreduce_kernel (19 flat args, mangled/typed) 6/11 (missing A, B, k, lda, ldb); union 11/11. fp16 → cutlass_75_tensorop_s1688gemm_f16_128x256_nn (CUTLASS inside cuBLAS), 360 B, 10/11; stores n,m,k at +0/+4/+8 and B(+280) BEFORE A(+288): operand swap. Hidden +48 = -(ldb·4·X − 32): X = 48 base/tn, 96 tinym, 56 splitk (fits all 4 exactly). +132 = 4864/4876/4132/36, moves with lda (tn: lda −6 → +12): unexplained
Status:   RAN-OK (+48 formula INFERRED from 4 points)
Means:    names split across a LAUNCH SEQUENCE (gemm → reduce) = a host-side call graph; cuBLAS ships CUTLASS kernels whose schema can be DWARF-labelled by building the same template with -G; operand swap means naive name transfer mislabels A↔B, m↔n

## E16 · 2026-12-11 · B5 label CUTLASS-in-cuBLAS (steps/stepB5.sh)
Tried:    -G rebuild of GemmUniversal<f16 col, f16 col, f32 C, Sm75 TensorOp, 128x256x32 / 64x64x32 / 16x8x8, LinComb<f32,1>, swizzle<8>, 2 stages, align 1,1>, explicit Kernel2 instantiation; C ColumnMajor then RowMajor; DWARF Params picked by size + coverage of the 23 canary offsets; join with the B4 fp16 words
Expected: one variant gives exactly 360 B (cuBLAS ships a CUTLASS ≥ 2.x with the same GemmUniversal Params); every canary word lands on a DWARF leaf (0 padding); swap rule holds for ≥ 20/23 (cuBLAS B → ptr_A/params_A, A → ptr_B, n → problem_size[0])
Got:      (E17)
Status:   pending
Means:    can closed-library kernels be DWARF-labelled by rebuilding their open template?

## E17 · 2026-12-11 · B5 attempt 1 result
Tried:    stepB5.sh with CUTLASS head 53cf432
Expected: see E16
Got:      both C layouts build (16 s / 13 s) but Params = 0x170 = 368 B vs cuBLAS 360 B; C layout does not change the size
Status:   RAN-FAILED (version drift, not tooling)
Means:    head CUTLASS has 8 more bytes of Params than the one cuBLAS 12.6 was built with. Retry 1: CUTLASS v3.5.1 (CUDA 12.6 era), shallow tag clone; expect 360 B

## E18 · 2026-12-11 · B5 retry 1 (v3.5.1) + diagnostic join (retries now exhausted for size match)
Tried:    stepB5.sh building head and v3.5.1 × {C col, C row}; then join the 23 canary words against v3.5.1's 368-B DWARF layout, with and without one 8-B gap
Expected: v3.5.1 = 360 B
Got:      v3.5.1 also 368 B (all 4 builds 368). Layout offsets 0–252 match field-for-field: problem_size=(n,m,k), params_A.stride_=ldb, params_B.stride_=lda, params_C/D strides=ldc·4…, alpha 248, beta 252. From 256 on cuBLAS sits 8 B earlier: ours has 4 output_op pointers (alpha_ptr, beta_ptr, alpha_ptr_array, beta_ptr_array = 32 B), cuBLAS's has room for 3. Score: no gap 20/23; one gap at 256 → **23/23**, 0 padding hits. ptr_A=cuBLAS B, ptr_B=cuBLAS A, ptr_C=C, ptr_D=C (in-place)
Status:   RAN-OK for the join; size match RAN-FAILED (2 retries used, stopped)
Means:    YES, a closed cuBLAS kernel can be DWARF-labelled by rebuilding its open template, up to one epilogue-version gap; the canary confirms the A↔B, m↔n swap exactly. Caveat: gap position fitted on the scored data (1 free param); cuBLAS's CUTLASS version is unknown (not head, not 3.5.1)

## E19 · 2026-12-11 · run_all.sh end to end (B1–B5)
Tried:    rm raw/B1..B5, run steps/run_all.sh
Expected: all exit 0; B1 25/31, B2 0x900, B3 11/11 (gemm+Lt), B4 6 kernels with same scores, B5 368 B ×4 and 20/23 / 23/23
Got:      (E20)
Status:   pending
Means:    are all logged numbers reproducible from scratch?

## E20 · 2026-12-11 · B6 epilogue variants (steps/stepB6.sh), Expected written before run
Tried:    host sizeof(Op::Params) screen for every epilogue/thread op on CUTLASS head, then -G build of the GemmUniversal instance with any op whose Params is 32 B (= 8 B less than LinearCombination's 40)
Expected: ScaleType variants change nothing (Params is the same struct); ops that predate alpha_ptr_array (e.g. Clamp/Relu/older-style) may have 3 pointers → one gives 360 B. Probability ~40%; else go to tag sweep
Got:      (E21)
Status:   pending
Means:    is the 8 B an epilogue choice or a version difference?

## E21 · 2026-12-11 · E19 + E20 results
Got (E19): run_all.sh exit 0; every logged number reproduced (B1 25/31, B2 0x900 / 78 xmma, B3 11/11 both, B4 6 kernels, B5 368 ×4, 20/23 → 23/23)
Got (E20): ScaleType variants all 40 B (as expected: no effect). Clamp/GELU/Sigmoid/Silu/HardSwish/Relu0 = 24 B (→ would give 352). **LinearCombinationRelu = 32 B; -G build of the instance = 0x168 = 360 B exactly**, on head, no version change
Status:   RAN-OK (E19, E20)
Means:    the 8 B is an epilogue choice, not version drift: cuBLAS's fp16 kernel is a ReLU-epilogue CUTLASS instance (alpha, beta, threshold, alpha_ptr, beta_ptr). Tag sweep skipped (not needed)

## E22 · 2026-12-11 · B7 unfitted score + coverage (steps/stepB7.sh)
Tried:    DWARF of the 360-B Relu rebuild, join the 23 B4 canary words with NO gap; 2 new fp16 canary shapes (fp16b, fp16c) for coverage of all 90 words
Expected: 23/23 unfitted, 0 padding; +256 = ReLU threshold holding a constant that disables ReLU (e.g. -inf or -FLT_MAX); same kernel for all 3 shapes; coverage ≈ 23 canary / ~10 derived (grid, k-size, swizzle) / ~10 constant / ~45 zero
Got:      (E23)
Status:   pending

## E23 · 2026-12-11 · B7 result
Got:      **UNFITTED 23/23, 0 padding hits** against the 360-B LinearCombinationRelu rebuild (head 53cf432). Same kernel for fp16/fp16b/fp16c. Coverage of 90 words: canary=37, derived=16, constant=13, zero=24. Derived: grid_tiled_shape ×3, batch_count (=split-K slices 2/2/4, serial split-K), gemm_k_size, semaphore ptr low word, inc_next, params_C/D increment/advance group+cluster, and +260 PADDING (changes per run = uninitialised host bytes). Constant: swizzle_log_tile=3, inc_advance=0x40, 6× 0xffffffff sign-extension high words, 5× 0x5 pointer high words, **threshold = 0xffffffff (NaN)**
Status:   RAN-OK
Means:    the gap is closed without fitting: cuBLAS runs a ReLU-epilogue CUTLASS kernel and disables ReLU by passing a NaN threshold. Expected wrong on: threshold (NaN, not -inf); canary count (37 incl. 64-bit halves, not 23); one padding word carries host garbage (leak of uninitialised host memory into kernel args)

## E24 · 2026-12-11 · Hopper run 1 (H100, CUDA 12.8.61, cuBLAS 12.8.3; run by user on cluster)
Tried:    hopper_bundle.tgz (run_hopper.sh; shapes base tinym tn splitk fp16 fp16b fp16c)
Expected: (README_hopper v1) sm90 xmma / cutlass3x kernels; ≥ 1 single 0x900 = 2,304 B param; alpha, beta, ptrs verbatim, dims/strides verbatim or derived; split-K union 11/11
Got:      (as reported by user; hopper_out.tgz not found in $SCOUT_OUT, so raw not yet inspected) all calls 11/11 via the union of kernels; split-K and fp16 split 8/11 GEMM + 6/11 reduce as on sm_86. NO sm90 kernel: fp32 → sm80_xmma (752 / 1504 B); fp16 → cutlass_75 tensorop …_align1 (360 B, same kernel as laptop B4)
Status:   RAN (remote) — 2,304-B prediction FAILED; canary-union result REPRODUCED on a second arch
Means:    vs B4: verbatim/union behaviour transfers sm_86 → sm_90; kernel choice did not reach the Hopper path. Hypothesis (user, INFERRED): odd canaries break 16-B alignment, so TMA/wgmma kernels are ineligible; fp32 without TF32 has no sm90 tensor kernel. The "_align1" suffix on the fp16 kernel fits this. Next: bundle v2 (E25)

## E25 · 2026-12-11 · Hopper bundle v2 (compile check only)
Tried:    canary.cu dtype code (0 fp32, 1 fp16, 2 bf16, 3 fp32+FAST_TF32 with TF32 math mode); 16-aligned shapes a_* with m=1040 n=1072 k=1248 lda=1056 ldb=1264 ldc=1088 (user's example had lda < m, invalid); odd controls o_bf16, o_tf32; sumhop.py prints per launch phase / bytes / api_verbatim / HOPPER_HIT (≥ 2000 B)
Expected: see README_hopper v2
Got:      sm_90a compile OK; offline sumhop on laptop B4 dumps reproduces 176/208/360 B and 11/11, 8/11, 6/11, 10/11; path scan 0 hits
Status:   RAN-OK (laptop, no GPU run)

### Dead ends (added)
- E18 tag sweep idea: unnecessary; the 8 B was the epilogue op, not the CUTLASS version

---

### Could work
- Canary labelling of closed-library kernel structs: 11/11 API args land verbatim (E12). Confirm: rerun canary.cu with 3 shapes that select different kernels (small m, transposes, k ≫ m for split-k) and check every API arg still lands.
- Paired-build role labelling holds on a new mainloop: 0.81 held-out (E7). Confirm: Conv2d fprop (different Params schema) with the same frozen rules.
- Name-from-host as a GenNm call edge (framing 1): the launch site maps API names onto slots (E12). Confirm: name the 176-B struct's slots from E12 and check the same offsets hold in a 2nd ampere_sgemm variant (e.g. _tn).

### Opens up
- Same kernel (ampere_sgemm_128x64_nn) serves both cublasSgemm and cublasLtMatmul; Lt only adds D and workspace (E12). That could give a cross-API consistency check.
- Hopper xmma: one 2,304-B struct (E10), so canaries could map a struct ~13× larger, a far richer target.
- Unexplained words (+48 int64 −290080, +132 4864) are likely tile/iteration counts; solving them = recovering the kernel's tiling math (E12).
- xmma names are unmangled but encode dtype, layout, tile and features (E9): free weak labels.
- CUPTI driver callbacks capture launches even from statically linked cudart (E12), so an LD_PRELOAD shim isn't needed.

### Dead ends
- System-wide installs (apt poppler-utils) for PDF text: refused, and against the rules; use pypdf in the venv (E4).
- Expecting ampere sgemm to use flat typed args like sgemm_largek: it uses a 176-B struct (E12).
- First-N cubin scan for sm_90 xmma: xmma lives deep in sm_90a cubins (180th); byte-grep the cubin for the name first (E9/E10).
- extras/CUPTI path: not present on this install; CUPTI is in the main CUDA tree (E12).

## E26 · 2026-12-12 · corrections found while sourcing WRITEUP.md (no new runs; existing captures + CUTLASS source)
Tried:    re-derive each WRITEUP number from raw/; hash word +260 in the existing fp16 captures; read linear_combination_relu.h
Expected: none written beforehand (audit, not an experiment)
Got:      (1) +260 differs between two runs of the SAME fp16 shape (B4 vs B7 captures), threshold 0xffffffff in all 4. E23 only compared different shapes, so its "changes per run" was not yet shown then. (2) CUTLASS set_k_partition sets threshold to all-ones, comment "set to NaN to make ReLU no-op", for non-final split-K partitions. (3) fp16 ldc is never verbatim, only x4/x32/x128, so "every API argument verbatim in at least one launch" (README, WAKEUP) is FALSE for fp16. (4) E24 says fp16 splits 8/11 + 6/11 "as on sm_86", but laptop fp16 was one launch at 10/11 (E15): unresolved until hopper_out.tgz is read. (5) README described RRR wrongly; it is Record-Remix-Replay
Status:   RAN (hashes, source read); "uninitialised host memory" and "ReLU disabled" are INFERRED
Means:    README and FINDINGS corrected

## E27 · 2026-12-12 · Hopper run 2 (bundle v2; H100 80GB HBM3, CUDA 12.8.61, cuBLAS 12.8.3; run by user)
Tried:    hopper_v2_out.tgz (sha256 7175a30a…fb8190b5, verified); 9 calls: odd controls + aligned shapes in fp32/TF32/fp16/bf16
Expected: (README_hopper v2, written before the run) ≥ 1 of a_fp16/a_bf16/a_tf32 picks an sm90 kernel, about 2,304 B, alpha/beta/pointers verbatim; a_fp32 stays sm80, no hit; odd controls reproduce run 1, no hit
Got:      a_tf32 → sm90_xmma_gemm_f32f32_tf32f32_…_tilesize64x128x32, ONE 0x900 = 2,304 B param at offset 48, 11/11 verbatim. The "2,352 B" in the v2 SUMMARY is a sumhop.py bug (offset + size). o_tf32 → cutlass_80_tensorop_s1688gemm_128x256 360 B (8/11) + splitKreduce (6/11). a_fp32 → sm80_xmma 752 B, 11/11. Odd base/splitk/fp16 pick the same kernels as run 1. a_fp16, a_bf16 → status success ("ok"), ONE launch captured each, but cuFuncGetName and cuFuncGetParamInfo both failed (name "?", 0 params): undecoded, NOT zero launches. reduce kernel is 220 B of params (v2 SUMMARY's 224 is the same bug)
Status:   RAN (remote), checked against raw. Size prediction HIT (2,304 exactly); sm80 and control predictions HIT; fp16/bf16 UNDECIDED
Means:    the sm90 path is reachable and the canary method works on it. Alignment explains the fallback for TF32, but a_tf32 and o_tf32 also differ in dimensions: consistent with, not proof
Map:      (steps/map_struct.py, offsets within the struct) m +16 +1108; n +20; k +24; alpha +208; beta +1088; A +232 +1216; B +240 +1280; C +664 +688 +1344 +1408 +1792 +1856; lda +776 +824; ldb +784 +848; ldc +792 +800 +872 +896. 576 words = 42 canary (incl. both halves of 8-byte values) / 320 zero / 214 other. From +1216 on, 64-byte blocks repeat pointer, m-1/n-1/k-1 and lda*4/16, ldb*4/16, ldc*4/16: looks like TMA descriptors with strides in 16-byte units (INFERRED), which would explain why unaligned strides are ineligible

## E28 · 2026-12-12 · E24 (run 1) checked against raw
Tried:    hopper_out.tgz (sha256 82a281bd…737c0efb, verified) vs E24
Expected: none (verification)
Got:      MATCH: no sm90 kernel; fp32 → sm80_xmma; fp16 → cutlass_75 tensorop align1, 360 B; fp16 and split-K = 8/11 + 6/11; union 11/11 for every call. MISMATCH: (1) "1504 B" is two launches of 752 B summed by the v1 summary: a main and a split_k kernel with byte-identical arguments, each 11/11 alone; (2) fp16 is NOT the laptop kernel: 256x128 tile vs 128x256; (3) fp16 split "as on sm_86" is wrong, the laptop made one launch at 10/11 (E15). GAPS: dump_base.tsv is empty (a later rerun without a GPU truncated it; run_base.log shows cuptiSubscribe error 15), so run 1 base rests on match_base.txt; run 2's base dump confirms kernel, size and score. Run 1 raw does not record the GPU model (nvidia-smi failed)
Status:   RAN; E24 verified apart from the mismatches above

## E29 · 2026-12-12 · bundle v3 (compile + link check only)
Tried:    diagnose the undecoded a_fp16/a_bf16 launches; rebuild as hopper_bundle_v3.tgz
Expected: (in README_hopper v3) both decode as CUkernel handles → sm90_xmma, 2,304 B, 11/11
Got:      canary.cu v2 already checked every cuBLAS status and already handled cuLaunchKernel, cuLaunchKernelEx and both _ptsz variants, so neither was the cause. v3: on failure tries cuKernelGetName / cuKernelGetFunction / cuKernelGetParamInfo, logs all error codes, the CUPTI function and symbol name; STATUS line per cuBLAS call; GPU name from the runtime; sizes summed correctly; raw/ never overwritten. sm_90a compile + link OK; new summary checked offline on run 2 dumps. 9238 B, sha256 7e1d010fd65051a352e8c393725d05ff76eb3f80bf95db97c7ddfe36f619010a
Status:   RAN-OK (laptop, no GPU). "The handle is a CUkernel" is INFERRED until run 3
