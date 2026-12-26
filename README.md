# gpu-symrec

Recovering the meaning of kernel arguments in closed GPU libraries such as cuBLAS.

Two sources of names are combined:

- **Paired builds.** The same CUTLASS kernel is built with debug information and with `-O3`. The DWARF data of the debug
  build names each field of the parameter struct, and those names are applied to the parameter reads in the `-O3`
  machine code.
- **Canary values.** cuBLAS is called with a different value for every argument. A CUPTI callback records the argument
  bytes of each launched kernel, which shows where each API argument ends up.

## Results

Measured with cuBLAS from CUDA 12.6 on an RTX 3050 laptop GPU (sm_86), except where an H100 is named.

- **Struct layout.** The 368-byte parameter struct of the CUTLASS `00_basic_gemm` kernel covers all 53 parameter reads
  of the `-O3` build, with none in padding.
- **Rule-based labels.** `label.py` guesses whether a field is a pointer, stride, dimension or scalar from how it is
  used. It scores 29 of 33 on the kernel it was written for, and 25 of 31 on a second CUTLASS example (majority
  baselines 0.48 and 0.45). Both kernels share the same struct.
- **cuBLAS arguments.** For `cublasSgemm`, all 11 arguments appear verbatim in the parameters of the launched kernel
  (`ampere_sgemm_128x64_nn`). Over five matrix shapes, some calls launch two kernels, which together hold all 11.
  The fp16 call shows 10 of 11; `ldc` appears there only in scaled form.
- **A CUTLASS kernel inside cuBLAS.** The fp16 call runs a CUTLASS kernel with a 360-byte struct. Rebuilding it with
  the `LinearCombinationRelu` epilogue gives a struct of the same size, and all 23 words that match a canary value fall on
  the expected field.
- **H100 (CUDA 12.8).** One call with TF32 compute launched an `sm90_xmma_gemm` kernel with a single 2,304-byte parameter that holds
  all 11 arguments verbatim. `raw/H2/SUMMARY.txt` lists the offsets, from a single capture.

The labels cover fields that the kernel reads. Fields of closed kernels that match no canary value stay unnamed unless a
matching open-source build exists.

## Run

Needs an sm_86 GPU, CUDA 12.x with cuBLAS and CUPTI, and Python 3. The scripts create a virtual environment and clone
CUTLASS.

```sh
bash steps/run_all.sh
```

It takes about 11 minutes, deletes and regenerates the sm_86 folders under `raw/`, and prints the summaries. The H100
capture is not part of it. The shapes for it are in `steps/canary.cu` (names starting with `o_` and `a_`), and
`steps/map_struct.py` prints the offsets from a dump.

## Layout

| Path | Content |
|---|---|
| `gt.py` | Flattens the parameter struct from DWARF into named fields |
| `label.py` | Rule-based labels from `-O3` machine code, scored against `gt.py` |
| `steps/S2.sh`, `steps/stepB1.sh` | Paired builds of two CUTLASS examples and their scores |
| `steps/S3.sh`, `steps/stepB2.sh` | Parameter layout of one sm_86 and one sm_90a kernel in cuBLASLt |
| `steps/canary.cu`, `steps/match.py` | Records kernel arguments and matches them to API arguments |
| `steps/stepB3.sh`, `steps/stepB4.sh` | Canary runs for one shape and for five shapes |
| `steps/stepB5.sh` to `steps/stepB7.sh` | Rebuild of the CUTLASS kernel found in cuBLAS, and the field check |
| `raw/` | Summaries of the runs |

## License

MIT. CUTLASS is cloned from [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) at build time and is not included.
