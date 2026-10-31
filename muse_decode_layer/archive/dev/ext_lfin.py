"""v300 LFIN patch for the embedded external MoE kernel (applied by dev/ext_slim.py before the name prefixing).
With a 5th scratch tensor (route -> ybuf row table) the kernel writes S.pos there after routing and exits after
phase B (no grid barrier, no final pass); okc_fin (a small PDL kernel in the same module) then does the per-route
RMS-normalised weighted sum into the output rows and the per-call cleanup the final section did."""

LFIN_SRC = r"""
namespace okc {
__global__ void __launch_bounds__(512) lfin_kernel(const float* __restrict__ ybuf, const int* __restrict__ posg,
    const float* __restrict__ tw, __nv_bfloat16* __restrict__ out, int* __restrict__ ctr, int* __restrict__ doneA,
    int* __restrict__ xready, int* __restrict__ doneAs, int jmax) {
  const int tk = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[16][8];
  __shared__ float rs[8];
  float w[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) w[s] = __ldg(tw + tk * 8 + s);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tk == 0) {
    for (int i = tid; i < jmax; i += 512) { doneA[i] = 0; xready[i] = 0; }
    for (int i = tid; i < jmax * 16; i += 512) doneAs[i] = 0;
    if (tid < 2) ctr[tid] = 0;
  }
  int q[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) q[s] = __ldcg(posg + tk * 8 + s);
  float4 a[8], b[8];
  float ps[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    ps[s] = 0.f;
    a[s] = make_float4(0.f, 0.f, 0.f, 0.f); b[s] = a[s];
    if (q[s] >= 0) {
      const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)q[s] * HD) + tid * 2;
      a[s] = __ldcg(src); b[s] = __ldcg(src + 1);
      ps[s] = a[s].x * a[s].x + a[s].y * a[s].y + a[s].z * a[s].z + a[s].w * a[s].w + b[s].x * b[s].x + b[s].y * b[s].y + b[s].z * b[s].z + b[s].w * b[s].w;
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
    for (int k = 0; k < 16; ++k) t += red[k][tid];
    rs[tid] = q[tid] >= 0 ? w[tid] * rsqrtf(t * (1.f / HD) + 1e-8f) : 0.f;
  }
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    const float r = rs[s];
    acc[0] += r * a[s].x; acc[1] += r * a[s].y; acc[2] += r * a[s].z; acc[3] += r * a[s].w;
    acc[4] += r * b[s].x; acc[5] += r * b[s].y; acc[6] += r * b[s].z; acc[7] += r * b[s].w;
  }
  uint4 o;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    ow[i] = *reinterpret_cast<uint32_t*>(&v);
  }
  *reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
}
}  // namespace okc
void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M) {
  int* ib = (int*)scratch[0].data_ptr();
  float* ss = (float*)scratch[1].data_ptr();
  float* ybuf = ss + okc::EMAX;
  int* doneAs = reinterpret_cast<int*>(ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)M); cfg.blockDim = dim3(512); cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, okc::lfin_kernel, (const float*)ybuf, (const int*)scratch[4].data_ptr(), (const float*)tw.data_ptr(),
                     (__nv_bfloat16*)out.data_ptr(), ib, ib + 8, ib + 8 + 512, doneAs, (int)okc::JMAX);
}
"""

TQ = "'" * 3


def apply(body):
    def rep(old, new):
        nonlocal body
        assert body.count(old) == 1, (old[:80], body.count(old))
        body = body.replace(old, new)
    rep("unsigned long long* dbg;\n};", "unsigned long long* dbg;\nint* posg;\nint lfin;\n};")
    rep("CTA_SYNC();\nwgs_gather(p, S);",
        "CTA_SYNC();\nif (p.lfin && blockIdx.x == 0) for (int i = tid; i < p.M * 8; i += NT) p.posg[i] = S.pos[i];\nwgs_gather(p, S);")
    rep('asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");\n#if OKC_FINPF && OKC_FINCOL && !OKC_WGS',
        'asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");\nif (p.lfin) return;\n#if OKC_FINPF && OKC_FINCOL && !OKC_WGS')
    o4 = "p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;"
    rep(o4, o4 + "\np.posg = scratch.size() > 4 ? (int*)scratch[4].data_ptr() : nullptr; p.lfin = p.posg != nullptr;")
    a = body.index("CUDA_SRC = r" + TQ) + len("CUDA_SRC = r" + TQ)
    e = body.index(TQ, a)
    body = body[:e] + LFIN_SRC + body[e:]
    rep("void okc_set_pdl(int64_t on);\n" + TQ,
        "void okc_set_pdl(int64_t on);\nvoid okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M);\n" + TQ)
    rep('functions=["okc_run", "okc_set_pdl"],', 'functions=["okc_run", "okc_set_pdl", "okc_fin"],')
    return body
