// cuBLASLt GEMM with an explicitly chosen algorithm: out[m, n] = x[m, k] @ W[n, k]^T (BF16 in, FP32 compute,
// BF16 or FP32 out, optional beta = 1 accumulation into out). Algorithms come from cublasLtMatmulAlgoGetHeuristic
// and are timed in prepare(); the chosen one is stored as raw bytes (cublasLtMatmulAlgo_t is a plain struct).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>

static cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) TORCH_CHECK(cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
  return h;
}

struct LtDesc {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  ~LtDesc() {
    if (op) cublasLtMatmulDescDestroy(op);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
  }
};

// column-major view: D (n x m) = W^T-as-stored (A: k x n, transposed) * x^T-as-stored (B: k x m)
static void make_desc(LtDesc& d, int64_t m, int64_t n, int64_t k, int64_t ldw, bool f32out) {
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, ldw);
  cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k);
  cublasLtMatrixLayoutCreate(&d.c, f32out ? CUDA_R_32F : CUDA_R_16BF, n, m, n);
}

// returns [count, 16] int64 (algo bytes as 8 x uint64, plus 8 slots: wsize, waves*1000, ...)
torch::Tensor lt_heuristics(int64_t m, int64_t n, int64_t k, int64_t ldw, int64_t f32out, int64_t maxalgos, int64_t wsbytes) {
  LtDesc d;
  make_desc(d, m, n, k, ldw, f32out);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t ws = (uint64_t)wsbytes;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  cublasLtMatmulHeuristicResult_t res[64];
  if (maxalgos > 64) maxalgos = 64;
  int got = 0;
  cublasLtMatmulAlgoGetHeuristic(lt_handle(), d.op, d.a, d.b, d.c, d.c, pref, (int)maxalgos, res, &got);
  cublasLtMatmulPreferenceDestroy(pref);
  auto out = torch::zeros({got, 16}, torch::kInt64);
  for (int i = 0; i < got; i++) {
    static_assert(sizeof(cublasLtMatmulAlgo_t) == 64, "algo size");
    memcpy(out[i].data_ptr<int64_t>(), &res[i].algo, 64);
    out[i][8] = (int64_t)res[i].workspaceSize;
    out[i][9] = (int64_t)(res[i].wavesCount * 1000);
    out[i][10] = (int64_t)res[i].state;
  }
  return out;
}

void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor algo, torch::Tensor ws, double beta) {
  const int64_t m = x.size(0), k = x.size(1), n = out.size(1);
  LtDesc d;
  make_desc(d, m, n, k, w.stride(0), out.scalar_type() == torch::kFloat32);
  cublasLtMatmulAlgo_t al;
  memcpy(&al, algo.data_ptr<int64_t>(), 64);
  const float alpha = 1.f, bt = (float)beta;
  auto st = at::cuda::getCurrentCUDAStream();
  cublasStatus_t s = cublasLtMatmul(lt_handle(), d.op, &alpha, w.data_ptr(), d.a, x.data_ptr(), d.b, &bt, out.data_ptr(), d.c,
                                    out.data_ptr(), d.c, &al, ws.data_ptr(), ws.numel(), st);
  TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed ", (int)s);
}
