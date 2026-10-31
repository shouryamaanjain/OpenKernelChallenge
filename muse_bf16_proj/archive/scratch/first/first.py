# When does a CTA's first W chunk land, after a cold-L2 flush, as a function of how it is fetched?
# 132 CTAs, step-major layout (chunk j of all CTAs contiguous). Per CTA: clock64 at start, at chunk-0 landing, at the
# landing of all NS chunks; globaltimer at start (launch skew). Modes:
#   0: TMA 1D bulk copies, NS chunks of CH bytes issued back to back at t=0 by one thread
#   1: TMA, chunk 0 split into 4 copies of CH/4 on 4 mbarriers (consumer could start on the first quarter)
#   2: LDG (256 threads, 16 B per load), all NS chunks issued at t=0, chunk 0 first
import sys, statistics, fcntl, os, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" :: "r"(b), "r"(ph) : "memory"); }
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ long long ck() { long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ uint4 ldg(const void* p) { uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
extern __shared__ __align__(1024) uint8_t smem[];
__global__ void __launch_bounds__(256) first(const uint8_t* __restrict__ w, int CH, int NS, int mode, uint32_t* out, long long* tl) {
  const int G = gridDim.x, c = blockIdx.x, t = threadIdx.x;
  long long g0 = gt(), c0 = ck(), c1 = 0, c2 = 0;
  uint64_t* bars = (uint64_t*)(smem + NS * CH);
  if (mode <= 1) {
    if (t == 0) {
      for (int s = 0; s < NS + 3; s++) mbar_init(sa(&bars[s]), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      if (mode == 0) {
        for (int j = 0; j < NS; j++) { uint32_t b = sa(&bars[j]); mbar_expect(b, CH); bulk(sa(smem + j * CH), w + ((long long)j * G + c) * CH, CH, b); }
        mbar_wait(sa(&bars[0]), 0); c1 = ck();
      } else {
        const int q = CH / 4;
        for (int i = 0; i < 4; i++) { uint32_t b = sa(&bars[NS + (i ? i - 1 : 0) * 0 + (i == 0 ? 0 : 0)]); (void)b; }
        // quarters of chunk 0 on bars[0], bars[NS], bars[NS+1], bars[NS+2]
        uint32_t qb[4] = {sa(&bars[0]), sa(&bars[NS]), sa(&bars[NS + 1]), sa(&bars[NS + 2])};
        for (int i = 0; i < 4; i++) { mbar_expect(qb[i], q); bulk(sa(smem + i * q), w + (long long)c * CH + i * q, q, qb[i]); }
        for (int j = 1; j < NS; j++) { uint32_t b = sa(&bars[j]); mbar_expect(b, CH); bulk(sa(smem + j * CH), w + ((long long)j * G + c) * CH, CH, b); }
        mbar_wait(qb[0], 0); c1 = ck();   // first quarter
        for (int i = 1; i < 4; i++) mbar_wait(qb[i], 0);
      }
      for (int j = 1; j < NS; j++) mbar_wait(sa(&bars[j]), 0);
      c2 = ck();
      if (*(volatile uint32_t*)smem == 0x12345678u) out[0] = 1;
    }
  } else {
    // LDG: thread t loads 16 B pieces t, t + 256, ... of each chunk; chunk 0 first
    const int per = CH / 16 / 256;   // loads per thread per chunk
    uint32_t acc = 0;
    uint4 v0[8];
    const uint8_t* b0 = w + (long long)c * CH;
    for (int i = 0; i < per && i < 8; i++) v0[i] = ldg(b0 + (i * 256 + t) * 16);
    uint4 vr[24];
    int n = 0;
    for (int j = 1; j < NS && n < 24; j++) for (int i = 0; i < per && n < 24; i++) vr[n++] = ldg(w + ((long long)j * G + c) * CH + (i * 256 + t) * 16);
    for (int i = 0; i < per && i < 8; i++) acc ^= v0[i].x ^ v0[i].w;
    __syncthreads();
    if (t == 0) c1 = ck();
    for (int i = 0; i < n; i++) acc ^= vr[i].y;
    __syncthreads();
    if (t == 0) c2 = ck();
    if (acc == 0x12345678u) out[0] = acc;
  }
  if (t == 0 && tl) { tl[c * 4] = g0; tl[c * 4 + 1] = c0; tl[c * 4 + 2] = c1; tl[c * 4 + 3] = c2; }
}
void run(torch::Tensor w, int64_t CH, int64_t NS, int64_t mode, torch::Tensor out, torch::Tensor tl) {
  auto st = c10::cuda::getCurrentCUDAStream();
  int sm = NS * CH + (NS + 4) * 8;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(first, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024); init = true; }
  first<<<132, 256, sm, st>>>((const uint8_t*)w.data_ptr(), (int)CH, (int)NS, (int)mode, (uint32_t*)out.data_ptr(), (long long*)tl.data_ptr());
}
"""
CPP = "void run(torch::Tensor w, int64_t CH, int64_t NS, int64_t mode, torch::Tensor out, torch::Tensor tl);"
ext = load_inline("first1", cpp_sources=CPP, cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
out = torch.zeros(4, dtype=torch.int32, device="cuda")
w = torch.randint(0, 255, (64 << 20,), dtype=torch.uint8, device="cuda")
clk = None
lk = open('/work/.gpu.lock', 'w')
fcntl.flock(lk, fcntl.LOCK_EX)
# SM clock estimate: clock64 vs globaltimer over a long spin
for CH, NS in ((24576, 4), (12288, 8), (8192, 4), (4096, 8)):
    for mode in (0, 1, 2):
        if mode == 2 and CH // 16 // 256 > 8: continue
        tls = []
        for r in range(15):
            tl = torch.zeros(132 * 4, dtype=torch.int64, device="cuda")
            FL.sum()
            ext.run(w, CH, NS, mode, out, tl)
            torch.cuda.synchronize()
            tls.append(tl.view(132, 4).cpu().double())
        firsts, alls, skew = [], [], []
        for t in tls:
            g0 = t[:, 0]; d1 = (t[:, 2] - t[:, 1]) / 1.755e3; d2 = (t[:, 3] - t[:, 1]) / 1.755e3   # us at ~1.755 GHz (H100 SXM boost)
            off = (g0 - g0.min()) / 1e3
            firsts.append(((off + d1).median().item(), (off + d1).max().item()))
            alls.append((off + d2).median().item())
            skew.append(off.max().item())
        f = lambda xs, i: statistics.median(x[i] for x in xs)
        print(f"CH {CH // 1024:2d}K NS {NS} mode {mode}: first chunk (from first CTA start) med {f(firsts, 0):.2f} max {f(firsts, 1):.2f} us"
              f" | all NS landed med {statistics.median(alls):.2f} | start skew {statistics.median(skew):.2f}", flush=True)
fcntl.flock(lk, fcntl.LOCK_UN)
