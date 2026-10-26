"""v100 = v94 + the pooler+router GEMV fused into the moe kernel for T <= 32. MUSE_FZ=1: phase P + phase R inside
moe_kernel (grid syncs, no overlap); MUSE_FZ=2 (default): moe_kernel_fz, roles split at start, routing + schedule
overlapped with the pooler phase, the expert weight stream starting right after the pooler tiles."""
import re
D = "/home/ubuntu/okc-work/muse_decode_layer/"
s = open(D + "sub_v101.py").read()
m = re.search(r'\nMOE_SRC = r"""(.*?)"""\n', s, re.S)
moe = m.group(1)
def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)
moe = rep(moe, """  __nv_bfloat16* out;
  int* ctrl;
};""", """  __nv_bfloat16* out;
  int* ctrl;
  // fused pooler (fz): 12-bit pooler+router tiles, escapes, h [M, 8192] (bf16), accumulators (zero at rest), gain, pn out
  int fz;
  const unsigned char* pwpk;
  const int* pesc_off;
  const int4* pesc;
  const __nv_bfloat16* ph;
  float* pacc;
  float* plog;
  const float* pgain;
  __nv_bfloat16* pnw;
};""")
m2 = re.search(r"struct Sched \{", moe)
moe = moe[:m2.end()] + "\n  int fzs, fzr;   // fused kernel: schedule built, phase-P flush staging drained" + moe[m2.end():]
pp = open(D + "dev/fuse/phase_p.cu").read()
pp = pp.replace("""__device__ void phase_r(const Params& p, int tid, int warp, int lane) {
  __shared__ float red_s[NTHREADS / 32];
  __shared__ float rsq_s;""", """__device__ void phase_r(const Params& p, unsigned char* smem, int tid, int warp, int lane) {
  float* red_s = reinterpret_cast<float*>(smem + PART_OFF);   // [NTHREADS / 32], rsq at [32]
  float& rsq_s = red_s[32];""")
fzk = open(D + "dev/fuse/fz_kernel.cu").read()
import re as _re
_i = s.index("__device__ __forceinline__ void warp_route8(")
_j = s.index("\n}\n", _i) + 3
_wr = s[_i:_j].replace("warp_route8(const float* __restrict__ lg, const float* __restrict__ bias,", "warp_route8_b(const float* __restrict__ lg, const float (&bv)[8],")
_wr = _re.sub(r"__ldg\(bias \+ (\d) \* 32 \+ lane\)", r"bv[\1]", _wr)
assert "__ldg(bias" not in _wr and _wr.count("bv[") == 8
fzk = "// warp_route8 with the bias already in registers (bv[k] = bias[32 k + lane])\n" + _wr + fzk
moe = rep(moe, """__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p, const __grid_constant__ CUtensorMap tm1,
                                                          const __grid_constant__ CUtensorMap tm2) {""",
          pp + fzk + """
__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p, const __grid_constant__ CUtensorMap tm1,
                                                          const __grid_constant__ CUtensorMap tm2,
                                                          const __grid_constant__ CUtensorMap tmh) {""")
moe = rep(moe, """  if (tid == 0) { S.rr = p.rr; S.wf = p.wf; S.ach = p.ach; S.ke = p.ke; S.wtr = 0; }
  __syncthreads();
  const int lstart = __ldg(p.ls_ptr);""", """  if (tid == 0) { S.rr = p.rr; S.wf = p.wf; S.ach = p.ach; S.ke = p.ke; S.wtr = 0; }
  __syncthreads();
  if (p.fz) {
    // fused pooler: the pooler + router GEMV, then routing + pn of token blockIdx.x (all tokens done: C_R). One token
    // tile width for every M <= 32 (rows past M are TMA zero fill): several inlined wgmma variants made ptxas serialize
    // the kernel's wgmma (C7514)
    phase_p<32>(p, &tmh, smem, tid, warp, lane);
    phase_r(p, smem, tid, warp, lane);
  }
  const int lstart = __ldg(p.ls_ptr);""")
moe = rep(moe, """      p.ctrl[C_DQ + 1] = 0;
      p.ctrl[C_EXIT] = 0;""", """      p.ctrl[C_DQ + 1] = 0;
      p.ctrl[C_P] = 0;
      p.ctrl[C_R] = 0;
      p.ctrl[C_RT] = 0;
      p.ctrl[C_EXIT] = 0;""")
moe = rep(moe, """                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss) {
  Params p;""", """                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss,
                 int64_t fz, torch::Tensor pwpk, torch::Tensor pesc_off, torch::Tensor pesc, torch::Tensor h, torch::Tensor pacc,
                 torch::Tensor plog, torch::Tensor pgain) {
  Params p;
  p.fz = (int)fz;
  p.pwpk = fz ? (const unsigned char*)pwpk.data_ptr() : nullptr;
  p.pesc_off = fz ? pesc_off.data_ptr<int>() : nullptr;
  p.pesc = fz ? (const int4*)pesc.data_ptr<int>() : nullptr;
  p.ph = fz ? (const __nv_bfloat16*)h.data_ptr() : nullptr;
  p.pacc = fz ? pacc.data_ptr<float>() : nullptr;
  p.plog = fz ? plog.data_ptr<float>() : nullptr;
  p.pgain = fz ? pgain.data_ptr<float>() : nullptr;
  p.pnw = fz ? (__nv_bfloat16*)x.data_ptr() : nullptr;""")
moe = rep(moe, """    cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);""",
          """    cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    cudaFuncSetAttribute(moe_kernel_fz, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);""")
moe = rep(moe, """  cudaError_t e = cudaLaunchKernelEx(&cfg, moe_kernel, p, tm1, tm2);""", """  CUtensorMap tmh;
  memset(&tmh, 0, sizeof(tmh));
  if (fz) {
    PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
    const int M = (int)x.size(0), TN = 32;
    cuuint64_t dims[2] = {8192, (cuuint64_t)M};
    cuuint64_t strides[1] = {8192 * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)TN};
    cuuint32_t es[2] = {1, 1};
    CUresult r = enc(&tmh, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, h.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (h) failed ", (int)r);
  }
  cudaError_t e = fz == 2 ? cudaLaunchKernelEx(&cfg, moe_kernel_fz, p, tm1, tm2, tmh)
                          : cudaLaunchKernelEx(&cfg, moe_kernel, p, tm1, tm2, tmh);""")
s = s[:m.start(1)] + moe + s[m.end(1):]
s = rep(s, '''                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss);
"""''', '''                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss,
                 int64_t fz, torch::Tensor pwpk, torch::Tensor pesc_off, torch::Tensor pesc, torch::Tensor h, torch::Tensor pacc,
                 torch::Tensor plog, torch::Tensor pgain);
"""''')
calls = re.findall(r'_moe_mod\(\)\.moe_forward\(.*?st\["mss"\]\)', s, re.S)
assert len(calls) == 3, len(calls)
for c in calls:
    s = s.replace(c, c[:-1] + ", 0, _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0])")
s = rep(s, """    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)
    else:""", """    if T <= GEMV_MAX_T and not _FZ:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)
    elif T > GEMV_MAX_T:""")
s = rep(s, """    if T <= GEMV_MAX_T and T > _RIKMAX:""", """    if T <= GEMV_MAX_T and _FZ:
        # fused: the pooler + router GEMV, routing and pn run inside the moe kernel
        _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], _MOERR,
                               logits, st["router_bias"], 0, st["mss"],
                               _FZ, st["pr_c"][0], st["pr_c"][1], st["pr_c"][2], h, p, logits, st["g_preexp"])
    elif T <= GEMV_MAX_T and T > _RIKMAX:""")
s = rep(s, """_RIKMAX = int(os.environ.get("MUSE_RIKMAX", "0"))  # T <= _RIKMAX: route in the moe kernel; above: in moeprep""",
         """_RIKMAX = int(os.environ.get("MUSE_RIKMAX", "0"))  # T <= _RIKMAX: route in the moe kernel; above: in moeprep
_FZ = int(os.environ.get("MUSE_FZ", "2"))   # T <= 32: pooler GEMV fused into the moe kernel (2: overlapped kernel)""")
s = s.replace("muse_layer_v101", "muse_layer_v100")
open(D + "sub_v100.py", "w").write(s)
print("ok")
