// Canary tracer: call cuBLAS with distinctive values for one SHAPE; a CUPTI driver callback dumps
// every launched kernel's argument bytes (offset/size from cuFuncGetParamInfo).
// usage: canary <dump.tsv> <shape>   shapes: base tinym tn splitk fp16 fp16b fp16c o_bf16 o_tf32 a_fp32 a_fp16 a_bf16 a_tf32
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cupti.h>   // pulls in generated_cuda_meta.h (cuLaunchKernel_params etc.)

static FILE *out; static std::string phase = "init";

// The handle passed to cuLaunchKernel* may be a CUfunction or a CUkernel (cast). Run 2 saw handles for which
// cuFuncGetName/cuFuncGetParamInfo both failed, so fall back to the cuKernel* queries and log every error code.
static void dump(const CUpti_CallbackData *ci, CUfunction f, void **kp, void **extra) {
  const char *name = nullptr; size_t o0, s0;
  CUresult rn = cuFuncGetName(&name, f), rp = cuFuncGetParamInfo(f, 0, &o0, &s0), kn = CUDA_SUCCESS, kf = CUDA_SUCCESS, kq = CUDA_SUCCESS;
  bool viaKernel = false;
  if (rn != CUDA_SUCCESS || rp != CUDA_SUCCESS) {
    CUkernel k = (CUkernel)f; CUfunction g = nullptr;
    if (rn != CUDA_SUCCESS) { name = nullptr; kn = cuKernelGetName(&name, k); if (kn != CUDA_SUCCESS) name = nullptr; }
    kf = cuKernelGetFunction(&g, k);
    kq = cuKernelGetParamInfo(k, 0, &o0, &s0); viaKernel = kq == CUDA_SUCCESS;
    if (!viaKernel && kf == CUDA_SUCCESS && g) f = g;
  }
  if (!name || !*name) name = ci->symbolName && *ci->symbolName ? ci->symbolName : "?";
  fprintf(out, "K\t%s\t%s\n", phase.c_str(), name);
  // H: how the handle was decoded. codes = cuFuncGetName, cuFuncGetParamInfo, cuKernelGetName, cuKernelGetFunction, cuKernelGetParamInfo
  fprintf(out, "H\t%s\t%s\tcodes=%d,%d,%d,%d,%d\tkernelParams=%d\textra=%d\tsymbol=%s\n", ci->functionName, viaKernel ? "CUkernel" : "CUfunction",
          (int)rn, (int)rp, (int)kn, (int)kf, (int)kq, kp != nullptr, extra != nullptr, ci->symbolName ? ci->symbolName : "-");
  size_t nParams = 0;
  char *buf = nullptr; size_t bsz = 0;                      // CU_LAUNCH_PARAM_BUFFER_POINTER path
  for (int i = 0; extra && extra[i] != CU_LAUNCH_PARAM_END; i += 2) {
    if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) buf = (char *)extra[i + 1];
    if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE) bsz = *(size_t *)extra[i + 1];
  }
  for (size_t i = 0;; i++) {
    size_t off, sz;
    if ((viaKernel ? cuKernelGetParamInfo((CUkernel)f, i, &off, &sz) : cuFuncGetParamInfo(f, i, &off, &sz)) != CUDA_SUCCESS) break;
    nParams++;
    const unsigned char *p = kp ? (const unsigned char *)kp[i] : (buf && off + sz <= bsz ? (unsigned char *)buf + off : nullptr);
    fprintf(out, "P\t%zu\t%zu\t%zu\t", i, off, sz);
    for (size_t b = 0; p && b < sz; b++) fprintf(out, "%02x", p[b]);
    fprintf(out, "\n");
  }
  if (!nParams && buf) {                                    // layout unknown but the packed buffer has an explicit size
    fprintf(out, "P\t0\t0\t%zu\t", bsz);
    for (size_t b = 0; b < bsz; b++) fprintf(out, "%02x", (unsigned char)buf[b]);
    fprintf(out, "\n");
  }
}

static void CUPTIAPI cb(void *, CUpti_CallbackDomain d, CUpti_CallbackId id, const void *data) {
  auto *ci = (const CUpti_CallbackData *)data;
  if (d != CUPTI_CB_DOMAIN_DRIVER_API || ci->callbackSite != CUPTI_API_ENTER) return;
  if (id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel || id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) {
    auto *p = (const cuLaunchKernel_params *)ci->functionParams; dump(ci, p->f, p->kernelParams, p->extra);
  } else if (id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx || id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) {
    auto *p = (const cuLaunchKernelEx_params *)ci->functionParams; dump(ci, p->f, p->kernelParams, p->extra);
  } else if (strstr(ci->functionName, "Launch")) {
    fprintf(out, "U\t%s\t%s\n", phase.c_str(), ci->functionName);    // launch path we don't decode
  }
}

struct Shape { const char *name; cublasOperation_t ta, tb; int m, n, k, lda, ldb, ldc; int fp16; bool lt; };
static const Shape SHAPES[] = {   // all values distinct so a match names exactly one API argument
  {"base",   CUBLAS_OP_N, CUBLAS_OP_N, 1237, 1361, 1489,  1499,  1511, 1523, false, true},
  {"tinym",  CUBLAS_OP_N, CUBLAS_OP_N,   37, 1361, 1489,    41,  1511,   43, false, false},
  {"tn",     CUBLAS_OP_T, CUBLAS_OP_N, 1237, 1361, 1489,  1493,  1511, 1523, false, false},
  {"splitk", CUBLAS_OP_N, CUBLAS_OP_N,   61,   67, 40009,   71, 40013,   73, false, false},
  {"fp16",   CUBLAS_OP_N, CUBLAS_OP_N, 1237, 1361, 1489,  1499,  1511, 1523, true,  false},
  {"fp16b",  CUBLAS_OP_N, CUBLAS_OP_N, 1279, 1409, 1531,  1543,  1549, 1553, true,  false},
  {"fp16c",  CUBLAS_OP_N, CUBLAS_OP_N, 1031, 1153, 1259,  1277,  1283, 1289, true,  false},
  // dtype code in the fp16 field: 0 fp32 (Sgemm), 1 fp16, 2 bf16, 3 fp32 with TF32 compute
  {"o_bf16", CUBLAS_OP_N, CUBLAS_OP_N, 1237, 1361, 1489,  1499,  1511, 1523, 2,     false},   // odd control
  {"o_tf32", CUBLAS_OP_N, CUBLAS_OP_N, 1237, 1361, 1489,  1499,  1511, 1523, 3,     false},   // odd control
  // 16-aligned canaries (all multiples of 16, all distinct, ld >= rows) so TMA/wgmma kernels stay eligible
  {"a_fp32", CUBLAS_OP_N, CUBLAS_OP_N, 1040, 1072, 1248,  1056,  1264, 1088, 0,     false},
  {"a_fp16", CUBLAS_OP_N, CUBLAS_OP_N, 1040, 1072, 1248,  1056,  1264, 1088, 1,     false},
  {"a_bf16", CUBLAS_OP_N, CUBLAS_OP_N, 1040, 1072, 1248,  1056,  1264, 1088, 2,     false},
  {"a_tf32", CUBLAS_OP_N, CUBLAS_OP_N, 1040, 1072, 1248,  1056,  1264, 1088, 3,     false},
};

// CK aborts on any error. ST does the same but also records the status (also when 0) as a T line in the dump and on stdout.
#define CK(x) do { auto r = (x); if (r) { fprintf(stderr, "%s failed %d line %d\n", #x, (int)r, __LINE__); if (out) fclose(out); return 1; } } while (0)
#define ST(label, x) do { int r = (int)(x); printf("STATUS %s %s=%d\n", S->name, label, r); fflush(stdout); \
  fprintf(out, "T\t%s\t%d\n", label, r); if (r) { fclose(out); return 1; } } while (0)
int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: canary dump.tsv shape\n"); return 2; }
  const Shape *S = nullptr;
  for (auto &s : SHAPES) if (!strcmp(s.name, argv[2])) S = &s;
  if (!S) { fprintf(stderr, "unknown shape %s\n", argv[2]); return 2; }
  out = fopen(argv[1], "w"); if (!out) { perror(argv[1]); return 1; }
  CUpti_SubscriberHandle sub;
  CK(cuptiSubscribe(&sub, (CUpti_CallbackFunc)cb, nullptr));
  CK(cuptiEnableDomain(1, sub, CUPTI_CB_DOMAIN_DRIVER_API));
  const float alpha = 3.25f, beta = 1.75f;
  const size_t es = (S->fp16 == 1 || S->fp16 == 2) ? sizeof(__half) : sizeof(float);
  const size_t na = (size_t)S->lda * (S->ta == CUBLAS_OP_N ? S->k : S->m);
  const size_t nb = (size_t)S->ldb * (S->tb == CUBLAS_OP_N ? S->n : S->k);
  const size_t nc = (size_t)S->ldc * S->n;
  void *A, *B, *C, *D, *ws; const size_t wsz = 32u << 20;
  CK(cudaMalloc(&A, es * na)); CK(cudaMalloc(&B, es * nb)); CK(cudaMalloc(&C, 4 * nc)); CK(cudaMalloc(&D, 4 * nc)); CK(cudaMalloc(&ws, wsz));
  fprintf(out, "S\t%s\tta=%d tb=%d fp16=%d\n", S->name, (int)S->ta, (int)S->tb, (int)S->fp16);
  fprintf(out, "V\tm\t%d\nV\tn\t%d\nV\tk\t%d\nV\tlda\t%d\nV\tldb\t%d\nV\tldc\t%d\nF\talpha\t%g\nF\tbeta\t%g\n",
          S->m, S->n, S->k, S->lda, S->ldb, S->ldc, alpha, beta);
  fprintf(out, "M\tA\t%p\t%zu\nM\tB\t%p\t%zu\nM\tC\t%p\t%zu\nM\tD\t%p\t%zu\nM\tworkspace\t%p\t%zu\n",
          A, es * na, B, es * nb, C, 4 * nc, D, 4 * nc, ws, wsz);
  cudaDeviceProp dp; CK(cudaGetDeviceProperties(&dp, 0)); fprintf(out, "G\t%s\n", dp.name); printf("GPU %s\n", dp.name);
  cublasHandle_t h; CK(cublasCreate(&h)); CK(cudaDeviceSynchronize());
  phase = std::string(S->name) + ":gemm";
  if (S->fp16 == 1 || S->fp16 == 2) {
    cudaDataType_t ti = S->fp16 == 1 ? CUDA_R_16F : CUDA_R_16BF;
    ST("cublasGemmEx", cublasGemmEx(h, S->ta, S->tb, S->m, S->n, S->k, &alpha, A, ti, S->lda, B, ti, S->ldb,
                    &beta, C, CUDA_R_32F, S->ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  } else if (S->fp16 == 3) {
    ST("cublasSetMathMode", cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
    ST("cublasGemmEx", cublasGemmEx(h, S->ta, S->tb, S->m, S->n, S->k, &alpha, A, CUDA_R_32F, S->lda, B, CUDA_R_32F, S->ldb,
                    &beta, C, CUDA_R_32F, S->ldc, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT));
  }
  else
    ST("cublasSgemm", cublasSgemm(h, S->ta, S->tb, S->m, S->n, S->k, &alpha, (float *)A, S->lda, (float *)B, S->ldb, &beta, (float *)C, S->ldc));
  ST("sync", cudaDeviceSynchronize());
  if (S->lt) {
    phase = "lt_setup";
    cublasLtHandle_t lt; CK(cublasLtCreate(&lt));
    cublasLtMatmulDesc_t op; CK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasLtMatrixLayout_t la, lb, lc, ld;
    CK(cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, S->m, S->k, S->lda)); CK(cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, S->k, S->n, S->ldb));
    CK(cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, S->m, S->n, S->ldc)); CK(cublasLtMatrixLayoutCreate(&ld, CUDA_R_32F, S->m, S->n, S->ldc));
    cublasLtMatmulPreference_t pref; CK(cublasLtMatmulPreferenceCreate(&pref));
    CK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
    cublasLtMatmulHeuristicResult_t hr; int nres = 0;
    CK(cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, ld, pref, 1, &hr, &nres));
    phase = std::string(S->name) + ":lt";
    ST("cublasLtMatmul", cublasLtMatmul(lt, op, &alpha, A, la, B, lb, &beta, C, lc, D, ld, &hr.algo, ws, wsz, 0));
    CK(cudaDeviceSynchronize());
  }
  fclose(out); printf("ok\n");
  return 0;
}
