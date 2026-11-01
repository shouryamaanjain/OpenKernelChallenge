"""v378 = v376 + LF2P: for M > nsm tokens (T 256) lfin runs as lfin2: one token per 256-thread CTA (4 CTAs / SM fit, all
tokens in one wave) and two passes over the token's local y rows (pass 1: sums of squares only, nothing kept; pass 2
re-reads the rows -- L1 / L2 hits -- for the weighted sum), so registers stay small and no CTA walks two tokens in series
(lfin's v32 tail ~6 us on the H100). Selected by _LFK 2 (okc_fin's lfk argument); YTOK path only.
usage: python3 dev/build_v378.py sub_v376.py sub_v378.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


K2 = r'''
// v378: lfin2 (M > nsm, YTOK): one token per 256-thread CTA, two passes over the local y rows (fp32, 16 KB each)
__global__ void __launch_bounds__(256, 4) lfin2_kernel(const float* __restrict__ ybuf, const float* __restrict__ tw,
    __nv_bfloat16* __restrict__ out, int* __restrict__ ctr, int* __restrict__ doneA, int* __restrict__ xready,
    int* __restrict__ doneAs, int jmax, int M, const int* __restrict__ ids, const int* __restrict__ lo_ptr, int nloc) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, tk = blockIdx.x;
  __shared__ float red[8][8];
  __shared__ float rs[8];
  const int lo = __ldg(lo_ptr);
  int q[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) { const int e = __ldg(ids + tk * 8 + s) - lo; q[s] = (e >= 0 && e < nloc) ? tk * 8 + s : -1; }
  const float rw = (tid < 8 && q[tid & 7] >= 0) ? __ldg(tw + tk * 8 + tid) : 0.f;   // moeprep's, ordered before XMOE's wait
#if OKC_LFTRIG
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (blockIdx.x == 0) {
    for (int i = tid; i < jmax; i += 256) { doneA[i] = 0; xready[i] = 0; }
    for (int i = tid; i < jmax * 16; i += 256) doneAs[i] = 0;
    if (tid < 2) ctr[tid] = 0;
  }
  float ps[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    ps[s] = 0.f;
    if (q[s] >= 0) {
      const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)q[s] * HD) + tid;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float4 v = __ldg(src + j * 256);
        ps[s] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      }
    }
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ps[s] += __shfl_xor_sync(0xffffffffu, ps[s], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int s = 0; s < 8; ++s) red[warp][s] = ps[s];
  }
  __syncthreads();
  if (tid < 8) {
    float t = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) t += red[k][tid];
    rs[tid] = rw * rsqrtf(t * (1.f / HD) + 1e-8f);
  }
  __syncthreads();
  float4 acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (q[s] >= 0) {
      const float r = rs[s];
      const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)q[s] * HD) + tid;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float4 v = __ldg(src + j * 256);
        acc[j].x += r * v.x; acc[j].y += r * v.y; acc[j].z += r * v.z; acc[j].w += r * v.w;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    __align__(8) __nv_bfloat162 h2[2];
    h2[0] = __floats2bfloat162_rn(acc[j].x, acc[j].y);
    h2[1] = __floats2bfloat162_rn(acc[j].z, acc[j].w);
    *reinterpret_cast<uint2*>(out + (size_t)tk * HD + (size_t)(tid + j * 256) * 4) = *reinterpret_cast<uint2*>(h2);
  }
}
}  // namespace okc
void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M, int64_t lfk, torch::Tensor ids,'''
rp('''}  // namespace okc
void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M, int64_t lfk, torch::Tensor ids,''', K2)
rp('''  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, okc::lfin_kernel,''', '''  cfg.attrs = at; cfg.numAttrs = 1;
  if (lfk >= 2 && M > nsm && ytok && g_okc_ytok) {   // v378: one token per 256-thread CTA, two passes
    cfg.gridDim = dim3((unsigned)M); cfg.blockDim = dim3(256);
    cudaLaunchKernelEx(&cfg, okc::lfin2_kernel, (const float*)ybuf, (const float*)tw.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
                       ib, ib + 8, ib + 8 + 512, doneAs, (int)okc::JMAX, (int)M, (const int*)ids.data_ptr(),
                       (const int*)lo_t.data_ptr(), (int)nloc);
    return;
  }
  cudaLaunchKernelEx(&cfg, okc::lfin_kernel,''')
rp('_LFK = int(os.environ.get("MUSE_LFK", "1"))', '_LFK = int(os.environ.get("MUSE_LFK", "2"))   # v378: 2 = lfin2 above nsm tokens', 1)
open(out, "w").write(s)
print("wrote", out, len(s))
