# FEASIBILITY: ReSym/GenNm-style symbol recovery on stripped SASS

Scouted 2026-12-10 in WSL Ubuntu-22.04 on an RTX 3050 Laptop (sm_86), driver 591.66, nvcc 12.6.85, CUTLASS `53cf432`.
Tags: **RAN** = executed and output seen. **INFERRED** = reasoning, reading, or a report I didn't execute.
Reproduce everything (30 s): `bash ~/scout/sass/steps/run_all.sh`. The lab notebook is `LOGBOOK.md` (E1–E15).

**Bottom line:** feasible, with a narrower scope than planned.
- **CUTLASS:** layout ground truth transfers cleanly from -G to -O3, and a 45-line use-based labeler gets 29/33 (scored on the same kernel its rules were tuned on).
- **cuBLASLt:** the one kernel checked takes flat arguments, not a struct, and its mangled name already gives every argument's type. For cuBLAS the open problem is **argument names**, not struct layout.

## 1. Prior art (checkpoint 1)

| Name | Link | Recovers / does | Overlap |
|---|---|---|---|
| CuLifter (MICRO'26) | arxiv.org/abs/2604.27486 (RAN: arXiv record checked) | SASS→LLVM IR. Register **types** via constraint propagation; 11,977 kernels incl. vendor libraries. **Scored by execution correctness** | partial, closest |
| cudad (2026) | github.com/vanehl-arial/cudad | SASS→pseudo-C, pointer roots, ABI params. No ground-truth scoring | partial |
| ghidra-cuda (2026) | github.com/xpu-forge/ghidra-cuda | Ghidra SASS processor/decompiler, sm_50–121 | partial (tooling) |
| denvdis (2025) | github.com/redplait/denvdis | SASS disassembler/patcher | none |
| CuAssembler | github.com/cloudcores/CuAssembler | SASS assembler, cubin I/O | none |
| CuAsmRL (2025) | arxiv.org/abs/2501.08071 (RAN: verified) | RL scheduling of SASS | none |
| PTXBench / "AI as a Compiler" (2026) | arXiv, IDs not captured | LLMs generating PTX | none |
| Whispering Pixels (2024) | arxiv.org/abs/2401.08881 | GPU uninitialised-register leaks | none |
| bare-metal / cuasmR (2026) | github.com/pjt222/bare-metal | Ampere SASS analysis | none |

**Verdict (INFERRED; ~17 searches; Semantic Scholar returned 429; no general web search): not already done.**
- CuLifter covers types, scored by execution.
- Nothing found recovers **names or param/struct layouts** from stripped SASS **scored against DWARF/source**.

Use cases (INFERRED): auditing closed GPU libraries (cuBLAS/cuDNN/ML runtimes), performance engineers reading vendor SASS, and GPU vulnerability analysis of stripped cubins.

## 2. Ground truth: CUTLASS `examples/00_basic_gemm` (real kernel, unmodified), sm_86

### 2a/2b. Builds and what each contains (RAN, `raw/step2/SUMMARY.txt`)
| | -G | -O3 -lineinfo |
|---|---|---|
| build time | 16 s | 5 s |
| cubin | 6,955,360 B, 20 functions | 279,392 B, 3 functions |
| device DWARF | `.debug_info`, `.debug_loc`, `.debug_line`, `.debug_abbrev`: names, types, member offsets, locations | `.debug_line` and `.debug_frame` only: **no names, no types** |
| KPARAM_INFO (Gemm kernel) | 1 param, offset 0, size 0x170 | 1 param, offset 0, size 0x170 |
| distinct `c[0x0][…]` operands | 7 (driver constants: 0x18/0x1c/0x20/0x24/0x28/0x118/0x11c) | 55: **53 in params 0x160–0x2cf**, plus 0x28 (stack) and 0x118 (global descriptor) |
| how fields are read | none directly; Params copied by an indexed loop `LDC R2, c[0x0][R2+0x160]` | 392 instructions read params directly |

### 2c. Can -G labels be mapped onto -O3? **PARTIAL-YES** (RAN)
- **Layout: yes.** It's the same 368-byte `Params`. The DWARF struct is picked by size **and** member-offset coverage: 1 struct of 0x170 B, and it covers all 53 -O3 reads. **53/53 reads land on a DWARF field, 0 on padding.**
- **Instruction level: no.** -G copies Params into local memory, so there is no per-field -G instruction to align.

Ground truth = DWARF offset→field, applied to the -O3 reads. Excerpt (full table in `raw/step2/label_table.tsv`; 33 of 50 fields are read):

| param off | c[0x0] | DWARF field | true class | -O3 uses (opcodes, one hop) |
|---|---|---|---|---|
| 0x000 | 0x160 | problem_size.m | dim | ISETP.GE / ISETP.LT |
| 0x018 | 0x178 | swizzle_log_tile | dim | SHF.L / USHF.L |
| 0x020 | 0x180 | params_A.stride_ | stride | IMAD.WIDE.U32, SHF.L.U64.HI |
| 0x040 | 0x1a0 | ref_A.ptr_ | pointer | IADD3, UIADD3 |
| 0x0c0 | 0x220 | ref_C.ptr_ | pointer | IADD3, ISETP.NE.U32 |
| 0x120 | 0x280 | output_op.alpha | scalar | FMUL |
| 0x128 | 0x288 | output_op.alpha_ptr | pointer | ISETP.NE.U32, LDG.E |
| 0x150 | 0x2b0 | gemm_k_size | dim | UIADD3, UIMAD |

Ground-truth classes over all 50 leaves: 24 stride, 12 pointer, 12 dim, 2 scalar.

### 2d. Non-LLM baseline (RAN; `label.py`, 45 lines)
Rules: dereferenced or null-checked → pointer; FP op → scalar; compare/select → dim; multiply/shift/add → stride. Registers loaded from params are followed one hop.

| version | accuracy on the 33 fields read |
|---|---|
| majority class ("stride") | 16/33 = 0.48 |
| v1 opcode at load only | 16/33 = 0.48 |
| v2 + one-hop def-use | 13/33 = 0.39 |
| **v3 pointer = deref/null-check** | **29/33 = 0.88** |

Misses: `ref_A.ptr_` and `ref_B.ptr_` (only ever added to, never dereferenced directly), `swizzle_log_tile` (shifts), `gemm_k_size` (multiplied). **Caveat:** the rules were tuned on this kernel, so 0.88 is an upper bound until scored on a held-out template family.

## 3. Target check: cuBLASLt (RAN; read-only; `raw/step3/SUMMARY.txt`)
- `libcublasLt.so.12.6.4.1` (491 MB): `cuobjdump -lelf` lists **2,993 ELFs, 102 for sm_86** (3 s). I extracted sm_86 cubins one by one, without dumping the library. The 3rd had 8 kernels with "gemm" in the name.
- Kernel picked: `sgemm_largek_lds64<true,true,5,5,4,4,4,34>(float*, const float*, const float*, int×6, const float*, const float*, float, float, int, int, int*, int*)`.
- **No params struct.** It takes 17 flat parameters, with `CBANK_PARAM_SIZE` 0x60 = **96 B**. It reads **26** distinct `c[0x0]` offsets across 63 instructions (901 SASS lines).
- **What survives:**
  - the mangled kernel name (38 symtab entries, 8 FUNC). It carries **every parameter's C++ type** and the template arguments (tile sizes).
  - no `.debug_info` (only `.debug_frame`)
  - 144 strings of 8+ characters
- INFERRED: cuBLASLt also ships CUTLASS-derived kernels that likely take a Params struct. That isn't checked; only 1 of 102 sm_86 cubins was opened.

## 4. Blocked
- **cuBLAS ground truth:** no DWARF, no source. Scoring needs a proxy: the public API's argument names (m, n, k, lda, alpha…) mapped through usage. INFERRED.
- **Held-out baseline score:** needs a 2nd CUTLASS template family built (minutes; not done, to stay in scope).
- **LLM step:** no training allowed; and ReSym's VarDecoder needs the gated StarCoderBase tokenizer plus ≥ 16 GB of VRAM, so it won't fit the laptop's 6 GB (see `~/scout/resym/SCOUT.md`).
- **Prior-art completeness:** Semantic Scholar was rate-limited (429) and no general web search was available.

## 5. Next step: feasible, with this plan
**Dataset:** CUTLASS examples and the CUTLASS profiler instances, built twice each (-G for labels, -O3 for inputs). **Split by template family, not by kernel**, since instances of one template are near-duplicates. Candidate families:
- SIMT GEMM (00_basic_gemm)
- Ampere TF32 tensor-op GEMM (14)
- FP16 tensor-op GEMM
- grouped GEMM
- Conv2d fprop/dgrad (implicit GEMM)
- epilogue-fused variants

Hold out whole families, e.g. all Conv for test.

**Labels**, per params offset:
1. role (pointer/stride/dim/scalar/flag)
2. field name (DWARF leaf, e.g. `ref_A.ptr_`, `params_C.advance_row`)
3. owner (operand A/B/C/D/epilogue)

For flat-arg kernels like cuBLAS, the same labels apply per argument; types are given by the symbol.

**ReSym adaptation (INFERRED):**
- **Input:** replace Hex-Rays pseudo-C with a per-offset "usage slice". That's the -O3 SASS instructions reached in one or two hops from each `c[0x0]` read. (ReSym's FieldDecoder already reasons over field-access expressions at offsets, which is the same shape.)
- **Output:** `offset: role, field_name, owner`.
- **Prolog step:** reuse it for cross-offset consistency: a pointer and its stride share an owner; 8-byte alignment; the sum of sizes is ≤ CBANK_PARAM_SIZE.
- **Start point:** `label.py` as the non-LLM baseline to beat on the held-out family.

**Single next action:** run step2 on the Ampere TF32 tensor-op family (14) with `label.py` frozen. That gives the first honest held-out number and tests whether 2c holds beyond SIMT.

## Commands (RAN)
```
bash ~/scout/sass/steps/run_all.sh          # 30 s; runs step2.sh then step3.sh
# step2: nvcc -Icutlass/include -Icutlass/tools/util/include -Icutlass/examples/common -std=c++17 -arch=sm_86 {-G | -O3 -lineinfo} -cubin basic_gemm.cu
#        cuobjdump -sass / -elf; python gt.py gemm_G.cubin k_O3.sass; python label.py k_O3.sass gt_params.tsv --table
# step3: cuobjdump -lelf libcublasLt.so; cuobjdump -xelf <sm_86 cubin> libcublasLt.so; cuobjdump -sass/-elf; nvdisasm -c
```
Outputs: `raw/step2/SUMMARY.txt`, `raw/step3/SUMMARY.txt`, `raw/step2/{gt_params,label_table}.tsv`.
