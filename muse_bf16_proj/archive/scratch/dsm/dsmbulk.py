# DSMEM bulk copy bandwidth (cluster of 2, 132 CTAs): each CTA copies B bytes of its shared memory into its peer's
# receive buffer with cp.async.bulk.shared::cluster.shared::cta (one or several chunks), the peer waits on its mbarrier.
# Compared with element-wise st.async pushes (16 B per thread). Judge-style graph timing minus a trivial graph.
import statistics, torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
template <int MODE>
__global__ void __launch_bounds__(256, 1) k(float* out, int bytes, int chunks) {
  extern __shared__ __align__(128) unsigned char sm[];
  __shared__ __align__(8) uint64_t bar;
  unsigned rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const unsigned peer = rank ^ 1;
  const uint32_t src = s2u(sm), dst = s2u(sm) + bytes, barl = s2u(&bar);
  for (int i = threadIdx.x; i < bytes / 4; i += blockDim.x) ((float*)sm)[i] = (float)(i + rank);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barl));
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(barl), "r"(bytes) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  uint32_t rdst, rbar;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(dst), "r"(peer));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(barl), "r"(peer));
  if (MODE == 0) {          // bulk copies, issued by thread 0
    if (threadIdx.x == 0) {
      const int cb = bytes / chunks;
      for (int c = 0; c < chunks; c++)
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(rdst + c * cb), "r"(src + c * cb), "r"(cb), "r"(rbar) : "memory");
    }
  } else if (MODE == 1) {   // bulk copies spread over the warps (one chunk per warp)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, cb = bytes / chunks;
    for (int c = warp; c < chunks; c += blockDim.x / 32)
      if (lane == 0)
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(rdst + c * cb), "r"(src + c * cb), "r"(cb), "r"(rbar) : "memory");
  } else {                  // element-wise st.async (16 B per thread per step)
    for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x) {
      const float4 v = ((const float4*)sm)[i];
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rdst + i * 16), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
    }
  }
  if (threadIdx.x == 0) {
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(barl) : "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) out[blockIdx.x] = ((float*)(sm + bytes))[7];
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
void run(torch::Tensor out, int64_t bytes, int64_t chunks, int64_t mode) {
  void* f = mode == 0 ? (void*)k<0> : mode == 1 ? (void*)k<1> : (void*)k<2>;
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * bytes);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(132); lc.blockDim = dim3(256); lc.dynamicSmemBytes = 2 * bytes; lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  cudaError_t e;
  if (mode == 0) e = cudaLaunchKernelEx(&lc, k<0>, (float*)out.data_ptr(), (int)bytes, (int)chunks);
  else if (mode == 1) e = cudaLaunchKernelEx(&lc, k<1>, (float*)out.data_ptr(), (int)bytes, (int)chunks);
  else e = cudaLaunchKernelEx(&lc, k<2>, (float*)out.data_ptr(), (int)bytes, (int)chunks);
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
'''
ext = load_inline("dsmbulk1", cpp_sources="void run(torch::Tensor out, int64_t bytes, int64_t chunks, int64_t mode);", cuda_sources=src,
                  functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(132, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=101):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
cfg = [(B, ch, md) for B in (16384, 65536, 98304) for (ch, md) in ((1, 0), (4, 0), (8, 1), (1, 2))]
gs = [graph(lambda B=B, ch=ch, md=md: ext.run(out, B, ch, md)) for B, ch, md in cfg]
gs.append(graph(lambda: ext.run(out, 1024, 1, 0)))   # ~empty transfer (reference)
t = tg(gs)
for (B, ch, md), v in zip(cfg, t):
    print(f"{B // 1024:4d} KB {['bulk x1 thread', 'bulk per warp', 'st.async'][md]:15s} chunks {ch}: {v - t[-1]:6.2f} us over a 1 KB copy  ({B / max(v - t[-1], 1e-3) / 1e3:.0f} GB/s per SM)")
