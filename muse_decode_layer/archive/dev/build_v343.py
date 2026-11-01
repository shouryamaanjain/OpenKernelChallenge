"""v343 = v338 + LF2: the XMOE combine (okc::lfin_kernel) runs two tokens per 1024-thread CTA when T > 132, so a T 256 call
is one wave of 128 CTAs instead of 256 one-token CTAs that queue behind XMOE's exit (its CTAs hold the whole register file).
Knob _X_LF2 / MUSE_LF2 (passed as bit 20 of M)."""
SRC, OUT = "sub_v338.py", "sub_v343.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep("""__global__ void __launch_bounds__(512) lfin_kernel(const float* __restrict__ ybuf, const int* __restrict__ posg,
    const float* __restrict__ tw, __nv_bfloat16* __restrict__ out, int* __restrict__ ctr, int* __restrict__ doneA,
    int* __restrict__ xready, int* __restrict__ doneAs, int jmax) {
  const int tk = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[16][8];
  __shared__ float rs[8];
  float w[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) w[s] = __ldg(tw + tk * 8 + s);""", """template <int TPX>   // v343: tokens per CTA (512 threads each)
__global__ void __launch_bounds__(512 * TPX) lfin_kernel(const float* __restrict__ ybuf, const int* __restrict__ posg,
    const float* __restrict__ tw, __nv_bfloat16* __restrict__ out, int* __restrict__ ctr, int* __restrict__ doneA,
    int* __restrict__ xready, int* __restrict__ doneAs, int jmax, int M) {
  const int grp = TPX > 1 ? (int)(threadIdx.x >> 9) : 0;
  const int tk0 = blockIdx.x * TPX + grp, tid = threadIdx.x & 511, lane = tid & 31, warp = tid >> 5;
  const bool act = tk0 < M;
  const int tk = act ? tk0 : 0;
  __shared__ float red_[TPX][16][8];
  __shared__ float rs_[TPX][8];
  float (&red)[16][8] = red_[grp];
  float (&rs)[8] = rs_[grp];
  float w[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) w[s] = __ldg(tw + tk * 8 + s);""")
rep("""  if (tk == 0) {
    for (int i = tid; i < jmax; i += 512) { doneA[i] = 0; xready[i] = 0; }""", """  if (blockIdx.x == 0 && grp == 0) {
    for (int i = tid; i < jmax; i += 512) { doneA[i] = 0; xready[i] = 0; }""")
rep("""  for (int s = 0; s < 8; ++s) q[s] = __ldcg(posg + tk * 8 + s);
  float4 a[8], b[8];""", """  for (int s = 0; s < 8; ++s) q[s] = act ? __ldcg(posg + tk * 8 + s) : -1;
  float4 a[8], b[8];""")
rep("""  *reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
}
}  // namespace okc""", """  if (act) *reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
}
}  // namespace okc""")
rep("""  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)M); cfg.blockDim = dim3(512); cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, okc::lfin_kernel, (const float*)ybuf, (const int*)scratch[4].data_ptr(), (const float*)tw.data_ptr(),
                     (__nv_bfloat16*)out.data_ptr(), ib, ib + 8, ib + 8 + 512, doneAs, (int)okc::JMAX);""",
    """  const bool two = ((M >> 20) & 1) && (M & 0xFFFFF) > 132;   // v343: two tokens per CTA (one wave at T 256)
  M &= 0xFFFFF;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(two ? (M + 1) / 2 : M)); cfg.blockDim = dim3(two ? 1024 : 512); cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  if (two)
    cudaLaunchKernelEx(&cfg, okc::lfin_kernel<2>, (const float*)ybuf, (const int*)scratch[4].data_ptr(), (const float*)tw.data_ptr(),
                       (__nv_bfloat16*)out.data_ptr(), ib, ib + 8, ib + 8 + 512, doneAs, (int)okc::JMAX, (int)M);
  else
    cudaLaunchKernelEx(&cfg, okc::lfin_kernel<1>, (const float*)ybuf, (const int*)scratch[4].data_ptr(), (const float*)tw.data_ptr(),
                       (__nv_bfloat16*)out.data_ptr(), ib, ib + 8, ib + 8 + 512, doneAs, (int)okc::JMAX, (int)M);""")
rep("""            xe.okc_fin(scr, wts[m0:m1], moe[m0:m1], m1 - m0)""",
    """            xe.okc_fin(scr, wts[m0:m1], moe[m0:m1], (m1 - m0) | ((1 << 20) if _X_LF2 else 0))   # v343""")
rep('_X_XTRIG = int(os.environ.get("MUSE_XTRIG", "1"))',
    '_X_LF2 = int(os.environ.get("MUSE_LF2", "1"))   # v343: lfin two tokens per CTA above 132 tokens\n_X_XTRIG = int(os.environ.get("MUSE_XTRIG", "1"))')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
