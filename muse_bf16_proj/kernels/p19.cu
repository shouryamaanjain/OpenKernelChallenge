// probe 19: pure weight streaming with a per-CTA (or per-SM) unit table and optional x-like L2 traffic per unit
namespace p19 {
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
template <int R, int SLOT>
__global__ void __launch_bounds__(512, 1) kern(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, const int* __restrict__ tab,
                                               long long* tl, float* sink, int xb, int xmod) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  long long t0 = gt();
  uint32_t smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  const int idx = tab[512] ? (int)smid : (int)blockIdx.x;
  const int u0 = tab[idx], u1 = tab[idx + 1];
  const uint8_t* base = w + (size_t)u0 * 1536;
  const int nu = u1 - u0;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * R * SLOT;
  auto issue = [&](int n) {
    const int u = warp + 16 * n;
    const uint8_t* p = base + (size_t)u * 1536 + lane * 16;
    const uint32_t sb = ring + (n % R) * SLOT;
    cp16(sb + lane * 16, p); cp16(sb + 512 + lane * 16, p + 512); cp16(sb + 1024 + lane * 16, p + 1024);
    if (SLOT > 1536 && xb) {
      const uint8_t* xp = x + (size_t)(((blockIdx.x * 7 + u) % xmod) * xb) + lane * 16;
      for (int o = 0; o < xb; o += 512) cp16(sb + 1536 + o + lane * 16, xp + o);
    }
  };
  const int mine = (nu - warp + 15) / 16;
  for (int n = 0; n < R; n++) { if (n < mine) issue(n); cp_commit(); }
  float acc = 0.f; long long tf = 0;
  for (int n = 0; n < mine; n++) {
    cp_wait<R - 1>(); __syncwarp();
    if (n == 0) tf = gt();
    const uint32_t sb = ring + (n % R) * SLOT;
    uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(sb + lane * 4));
    uint32_t v2; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v2) : "r"(sb + 1024 + lane * 4));
    acc += __int_as_float((v ^ v2) & 0x3f800001u);
    __syncwarp();
    if (n + R < mine) issue(n + R);
    cp_commit();
  }
  cp_wait<0>();
  __syncthreads();
  long long te = gt();
  if (acc == 12345.f) sink[0] = acc;
  if (threadIdx.x == 0 && tl) { tl[blockIdx.x * 4 + 0] = smid; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = tf; tl[blockIdx.x * 4 + 3] = te; }
}
}  // namespace p19

void p19_stream(torch::Tensor w, torch::Tensor x, torch::Tensor tab, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t xb, int64_t xmod) {
  auto st = at::cuda::getCurrentCUDAStream();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(p19::kern<6, 1536>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200000);
    cudaFuncSetAttribute(p19::kern<4, 3072>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200000);
    init = true;
  }
  long long* tlp = tl.numel() ? (long long*)tl.data_ptr() : nullptr;
  if (xb == 0)   // 16 warps x 6 x 1536 B = 144 KB
    p19::kern<6, 1536><<<G, 512, 200000, st>>>((const uint8_t*)w.data_ptr(), (const uint8_t*)x.data_ptr(), (const int*)tab.data_ptr(), tlp, (float*)sink.data_ptr(), 0, 1);
  else           // 16 warps x 4 x 3072 B = 192 KB
    p19::kern<4, 3072><<<G, 512, 200000, st>>>((const uint8_t*)w.data_ptr(), (const uint8_t*)x.data_ptr(), (const int*)tab.data_ptr(), tlp, (float*)sink.data_ptr(), (int)xb, (int)xmod);
}
