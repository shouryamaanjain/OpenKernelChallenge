}  // namespace xr

static PFN_cuTensorMapEncodeTiled_v12000 xr_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap xr_map(const void* ptr, int rows, int K, int box_rows) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = xr_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// w: BF16 [N, K] with the xr column order inside every 64-wide k-block (see xr_kern.inc); x BF16 [m, K]; out BF16 [m, N]
void xr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NC, int64_t CL, int64_t STG, int64_t B, torch::Tensor dbg) {
  long long* dbgp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  constexpr int MT = 128;
  TORCH_CHECK(m <= MT, "xr: m <= 128");
  TORCH_CHECK(K % (64 * CL) == 0, "xr: K must split into CL ranges of whole k-blocks");
  const int KS = K / 64 / (int)CL, ntiles = (N + (int)NC - 1) / (int)NC;
  TORCH_CHECK(KS % B == 0 && (KS / B) % 2 == 0, "xr: KS must be an even number of batches");
  CUtensorMap wmap = xr_map(w.data_ptr(), N, K, (int)NC);
  auto st = at::cuda::getCurrentCUDAStream();
#define XRL(nc, cl, stg, b)                                                                                           \
  if (NC == nc && CL == cl && STG == stg && B == b) {                                                               \
    using GG = xr::XGeo<MT, nc, cl, stg>;                                                                           \
    auto kf = xr::kern<MT, nc, cl, stg, b>;                                                                         \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)(ntiles * cl)); lc.blockDim = dim3((MT / 64 + 1) * 128); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, wmap, (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, N, K, KS, dbgp, ntiles); \
    TORCH_CHECK(e == cudaSuccess, "xr launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                         \
  }
  XR_LIST
  TORCH_CHECK(false, "xr: no instantiation for NC=", NC, " CL=", CL, " STG=", STG, " B=", B);
}
