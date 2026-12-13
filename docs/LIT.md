# LIT: GenNm across the CPU/GPU boundary

Budget used: **20 searches** (17 arXiv queries, 1 arXiv id-list, 2 Semantic Scholar queries that returned nothing usable); **16 papers downloaded**, 15 new plus ReSym from earlier.

**Reading depth: every row below is SKIMMED, none READ.** For each paper I read the abstract, then searched the full text for "limitations / future work / we leave" and for host↔device / launch-argument terms, and read those passages. No paper was read end to end, so `papers.csv` says read_fully = N throughout.

Not covered:
- VarBERT (S&P'24): no arXiv hit for its title.
- DBLP and the authors' homepages: not queried.
- PyTorch CUDA extension datasets: no search spent.

PDFs are in `$SCOUT_OUT/papers/moon/`; the index is `papers.csv`.

## 1. Closest work (GPU binaries)
| Paper | What it does | Host↔device names? | Limitation / future work (quoted briefly) | Tag |
|---|---|---|---|---|
| CuLifter (MICRO'26) | SASS → typed LLVM IR; register type recovery | No: types, scored by execution | "Results and Limitations" covers lifting validity only | SKIMMED |
| Kerncap (2026, AMD) | Intercepts HSA dispatches (LD_PRELOAD) and captures **kernel arguments**, grid and device memory to replay one kernel in isolation | Captures arg **bytes**; no names | "captures one kernel dispatch at a time"; joint replay is "future work" | SKIMMED |
| Record-Remix-Replay (2026) | Records each kernel's IR, launch config, **kernel arguments** and device state for evolutionary tuning | Bytes only; no names | n/a | SKIMMED |
| WarpGuard-attest (2026) | Joint CPU+GPU control-flow attestation; logs `cudaLaunchKernel` callsites; NVBit host+device tool | Crosses the boundary for **control flow**, not names | "data-only attacks inside the GPU are out of scope" | SKIMMED |
| WarpGuard-CFI (2026) | CFI for CUDA SASS binaries | No | none found | SKIMMED |
| SASS control-code field (arXiv 2611.24437) | Microbenchmarks an undocumented control-code field that appears 500k+ times in cuBLAS/cuDNN but never in nvcc output | No | none found | SKIMMED |
| Tensor-core bitwise (arXiv 2609.11356) | Black-box reconstruction of tensor-core numerics, compiler enforcement | No | (4 limitation passages, numerics only) | SKIMMED |
| F2Asm SASS encoders (2026) | Learns exact SASS encoders as affine maps | No | scheduler "remains future work" | SKIMMED |

## 2. Methods to borrow
| Paper | Borrowable piece | Limitation / future work | Tag |
|---|---|---|---|
| GenNm (NDSS'25) | Name propagation along the **call graph** plus data-flow validation; SymPO | O2/O3 "we leave it as future work"; semantic accuracy below context relevance | SKIMMED (this pass); repo run earlier |
| ReSym (CCS'24) | Field-access → struct-layout recovery; Prolog cross-check (unreleased) | Prolog code unreleased (repo issue #2) | SKIMMED |
| Nova (ICLR'25) | Assembly LM with hierarchical attention; same group | (9 passages; x86 only) | SKIMMED |
| DIRE / DIRTY | Rename+retype joint model; DWARF-aligned dataset | DIRTY: "fixed input size of 512 tokens"; out-of-vocab types | SKIMMED |
| Idioms (2025) | Joint code + **user-defined type** prediction (REALTYPE dataset) | Prior benchmarks mask UDTs | SKIMMED |
| STRIDE (2024) | N-gram retyping/renaming, less-is-more | transformer input-size limit (on DIRTY) | SKIMMED |
| JANUS (2026) | **Cross-language (JNI)** API-usage propagation for harnesses | "precision-scalability trade-off in static analysis across the JNI boundary" | SKIMMED |

## 3. Ground-truth sources (rough size, INFERRED)
| Source | Labels | Rough size |
|---|---|---|
| CUTLASS examples and profiler instances, -G vs -O3 | Params field names/offsets from DWARF (scout 2c) | ~90 examples, thousands of instances, but only **~20–40 template families** once split by family |
| Triton | JIT keeps the Python **argument names** in kernel metadata, paired with cubin | Large: every Triton kernel in PyTorch Inductor output |
| PyTorch CUDA extensions / ATen | Source available; build with -G | Hundreds of kernels |
| cuBLAS / cuBLASLt via canaries | API argument name → launch-argument slot (dynamic) | Only kernels reachable from the API calls exercised; 2,993 ELFs in the library |

## Who came closest and what they don't do
**Kerncap** and **Record-Remix-Replay** already intercept launches and capture kernel argument bytes. That is the mechanism B3 needs. They use it for replay and tuning, and never ask *which host-API argument* each slot holds. **WarpGuard** is the only work found that models the CPU→GPU launch boundary, and it does so for control flow. **CuLifter** recovers types inside the kernel. **Stop-gate: NOT met.** I found nobody who recovers kernel-argument **names** across the host/device boundary scored against ground truth.

## Moonshot framings (ranked)
1. **"Launch sites are call edges": GenNm's call-graph propagation extended across `cudaLaunchKernel`.**
   - Idea: host-side API names (public, documented) flow into device-side argument slots. Canaries give dynamic ground truth with no source code.
   - Novelty risk: low–medium. Capture is known (Kerncap); naming isn't.
   - 1-day experiment: B3.
   - Kill: under 50% of a cuBLAS kernel's argument slots receive an API value verbatim or by a simple derivation (×, +, transpose swap).
2. **Paired-build layout recovery for template libraries** (CUTLASS Params via -G DWARF → -O3).
   - Novelty risk: medium; CuLifter owns types, but not field names.
   - 1-day experiment: B1, the held-out family.
   - Kill: held-out role accuracy under 0.6 with frozen rules *and* under +15 pts over majority.
3. **Triton as a free name oracle:** argument names survive in JIT metadata, which makes a name-recovery benchmark for compiler-generated kernels.
   - Novelty risk: medium.
   - 1-day experiment: compile 20 Inductor kernels and count how many arg names are non-generic (`in_ptr0` vs `query`).
   - Kill: over 80% generic names, so nothing to learn.
