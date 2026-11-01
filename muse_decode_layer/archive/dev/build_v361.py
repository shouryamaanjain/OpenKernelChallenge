"""v361 = v356 + LFK: the XMOE final-combine kernel (our lfin, v300) loops over ceil(M / nsm) tokens per CTA, so the
T 133..264 cases (verify 32 = 256 tokens) run in one wave (lfin uses 90 registers x 512 threads: 1 CTA / SM, 2 waves at
T 256 before). q / w no longer dynamically indexed (64 B stack gone). Same math, same outputs. Knob _LFK (1 = on).
usage: python3 dev/build_v361.py sub_v356.py sub_v361.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rp("""    int* __restrict__ xready, int* __restrict__ doneAs, int jmax) {
  const int tk = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[16][8];
  __shared__ float rs[8];
  float w[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) w[s] = __ldg(tw + tk * 8 + s);
#if OKC_LFTRIG
  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");   // v334: the unpooler prefetches during lfin
#endif
  asm volatile("griddepcontrol.wait;\\n" ::: "memory");
  if (tk == 0) {
    for (int i = tid; i < jmax; i += 512) { doneA[i] = 0; xready[i] = 0; }
    for (int i = tid; i < jmax * 16; i += 512) doneAs[i] = 0;
    if (tid < 2) ctr[tid] = 0;
  }
  int q[8];
""", """    int* __restrict__ xready, int* __restrict__ doneAs, int jmax, int M) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[16][8];
  __shared__ float rs[8];
#if OKC_LFTRIG
  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");   // v334: the unpooler prefetches during lfin
#endif
  asm volatile("griddepcontrol.wait;\\n" ::: "memory");
  if (blockIdx.x == 0) {
    for (int i = tid; i < jmax; i += 512) { doneA[i] = 0; xready[i] = 0; }
    for (int i = tid; i < jmax * 16; i += 512) doneAs[i] = 0;
    if (tid < 2) ctr[tid] = 0;
  }
#pragma unroll 1
  for (int tk = blockIdx.x; tk < M; tk += gridDim.x) {   // v361: ceil(M / grid) tokens per CTA (one wave up to 2 x nsm)
  int q[8];
""")
rp("""  if (tid < 8) {
    float t = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) t += red[k][tid];
    rs[tid] = q[tid] >= 0 ? w[tid] * rsqrtf(t * (1.f / HD) + 1e-8f) : 0.f;
  }
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};""", """  if (tid < 8) {
    float t = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) t += red[k][tid];
    rs[tid] = __ldcg(posg + tk * 8 + tid) >= 0 ? __ldg(tw + tk * 8 + tid) * rsqrtf(t * (1.f / HD) + 1e-8f) : 0.f;
  }
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};""")
rp("""  *reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
}
}  // namespace okc
void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M) {""",
   """  *reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
  __syncthreads();   // red / rs are reused by the next token
  }
}
}  // namespace okc
void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M, int64_t lfk) {""")
rp("""  cfg.gridDim = dim3((unsigned)M); cfg.blockDim = dim3(512); cfg.stream = at::cuda::getCurrentCUDAStream();""",
   """  static int nsm = 0;
  if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
  const int per = lfk ? (int)((M + nsm - 1) / nsm) : 1;   // v361: tokens per CTA
  cfg.gridDim = dim3((unsigned)((M + per - 1) / per)); cfg.blockDim = dim3(512); cfg.stream = at::cuda::getCurrentCUDAStream();""")
rp("""                     (__nv_bfloat16*)out.data_ptr(), ib, ib + 8, ib + 8 + 512, doneAs, (int)okc::JMAX);""",
   """                     (__nv_bfloat16*)out.data_ptr(), ib, ib + 8, ib + 8 + 512, doneAs, (int)okc::JMAX, (int)M);""")
rp("void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M);",
   "void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M, int64_t lfk);")
rp("            xe.okc_fin(scr, wts[m0:m1], moe[m0:m1], m1 - m0)", "            xe.okc_fin(scr, wts[m0:m1], moe[m0:m1], m1 - m0, _LFK)")
rp('_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))   # v300: external MoE final pass on okc_fin (PDL combine kernel)\n',
   '_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))   # v300: external MoE final pass on okc_fin (PDL combine kernel)\n'
   '_LFK = int(os.environ.get("MUSE_LFK", "1"))   # v361: lfin loops over ceil(M / nsm) tokens per CTA (one wave at T 256)\n')
open(out, "w").write(s)
print("wrote", out, len(s))
