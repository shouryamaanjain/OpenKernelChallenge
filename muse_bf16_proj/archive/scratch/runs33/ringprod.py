# Steady-state W ring: which producer feeds a ring kernel's W stream fastest? 132 CTAs (1 / SM), each streams its own
# contiguous NCH x CB bytes through NS smem slots; warp 4 = producer, warps 0-3 = consumers (wait full[slot], read the
# slot with LDS.128, arrive empty[slot]). Judge-style (256 MB read flush, graph replay minus a trivial graph).
#   P 0: TMA bulk copy per chunk by lane 0 (expect_tx on full[slot], count 1)       = wq / mq / og / dg / wqx today
#   P 1: cp.async 16 B per lane by the whole producer warp + cp.async.mbarrier.arrive.noinc on full[slot] (count 32)
#   P 2: P 1 for the first NS chunks (the prologue), TMA for the refills
#   P 3: TMA, but chunk 0 split into CB / 6 KB head pieces with their own barriers (consumers start on piece 0)
# usage: python scratch/runs33/ringprod.py     (H100; the same kernel goes into the H200 probe)
import statistics, torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void mwaitp(uint32_t b, uint32_t par) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(b), "r"(par) : "memory");
}
template <int P>
__global__ void __launch_bounds__(160, 1) rp(const char* __restrict__ w, int nch, int cb, int ns, long long* ts, uint4* sink) {
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ __align__(8) unsigned long long bar[80];
  const long long t0 = gt();
  const char* p = w + (size_t)blockIdx.x * nch * cb;
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t fb = (uint32_t)__cvta_generic_to_shared(&bar[0]), eb = fb + 8 * 32, hb = fb + 8 * 64;
  constexpr int HP = 6144;   // P 3 head piece
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n16 = cb / 16;
  if (tid == 0) {
    for (int s = 0; s < ns; s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(fb + 8 * s), "r"((P == 0 || P == 3) ? 1 : 32));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(eb + 8 * s), "r"(4));
    }
    if (P == 3) for (int q = 0; q < cb / HP && q < 16; q++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(hb + 8 * q), "r"(1));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  long long t1 = 0;
  if (warp == 4) {
    for (int j = 0; j < nch; j++) {
      const int s = j % ns;
      if (j >= ns) mwaitp(eb + 8 * s, ((j / ns) - 1) & 1);
      const bool cpa = P == 1 || (P == 2 && j < ns);
      if (cpa) {
        if (P == 2 && j == 0 && lane == 0) {}  // (P 2 prologue uses count-32 arrivals: init count is fixed, see below)
        for (int i = lane; i < n16; i += 32)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + (uint32_t)(s * cb + i * 16)), "l"(p + (size_t)j * cb + i * 16) : "memory");
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb + 8 * s) : "memory");
      } else if (P == 3 && j == 0) {
        if (lane == 0) {
          for (int q = 0; q < cb / HP; q++) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(hb + 8 * q), "r"((uint32_t)HP) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(d + q * HP), "l"(p + (size_t)q * HP), "r"((uint32_t)HP), "r"(hb + 8 * q) : "memory");
          }
          asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(fb) : "memory");   // slot 0's phase 0 (no data)
        }
      } else if (lane == 0) {
        if (P == 2) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], 31;" :: "r"(fb + 8 * s) : "memory");   // count 32 = 31 + the expect_tx arrival
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb + 8 * s), "r"((uint32_t)cb) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(d + s * cb), "l"(p + (size_t)j * cb), "r"((uint32_t)cb), "r"(fb + 8 * s) : "memory");
      }
      __syncwarp();
    }
  } else {
    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    for (int j = 0; j < nch; j++) {
      const int s = j % ns;
      const uint4* q = (const uint4*)(sm + s * cb);
      if (P == 3 && j == 0) {   // head pieces as they land
        for (int h = 0; h < cb / HP; h++) {
          mwaitp(hb + 8 * h, 0);
          if (h == 0 && tid == 0) t1 = gt();
          for (int i = h * (HP / 16) + tid; i < (h + 1) * (HP / 16); i += 128) { const uint4 v = q[i]; acc.x ^= v.x; acc.y += v.y; acc.z ^= v.z; acc.w += v.w; }
        }
      } else {
        mwaitp(fb + 8 * s, (j / ns) & 1);
        if (j == 0 && tid == 0) t1 = gt();
        for (int i = tid; i < n16; i += 128) { const uint4 v = q[i]; acc.x ^= v.x; acc.y += v.y; acc.z ^= v.z; acc.w += v.w; }
      }
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(eb + 8 * s) : "memory");
    }
    if (acc.x == 0x9E3779B9u) sink[tid] = acc;
  }
  __syncthreads();
  if (tid == 0) { ts[blockIdx.x * 3] = t0; ts[blockIdx.x * 3 + 1] = t1; ts[blockIdx.x * 3 + 2] = gt(); }
}
void rp_run(torch::Tensor w, int64_t grid, int64_t nch, int64_t cb, int64_t ns, int64_t prod, torch::Tensor ts, torch::Tensor sink) {
  const int smem = (int)(ns * cb);
  auto st = at::cuda::getCurrentCUDAStream();
#define RPM(pp) if (prod == pp) { auto kf = rp<pp>; cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024); \
    kf<<<(unsigned)grid, 160, smem, st>>>((const char*)w.data_ptr(), (int)nch, (int)cb, (int)ns, (long long*)ts.data_ptr(), (uint4*)sink.data_ptr()); return; }
  RPM(0) RPM(1) RPM(2) RPM(3)
}
'''
ext = load_inline("ringprod1", cpp_sources="void rp_run(torch::Tensor w, int64_t grid, int64_t nch, int64_t cb, int64_t ns, int64_t prod, torch::Tensor ts, torch::Tensor sink);",
                  cuda_sources=src, functions=["rp_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
G = 132
buf = torch.empty(52 << 20, dtype=torch.uint8, device='cuda')
ts = torch.zeros(G * 3, dtype=torch.int64, device='cuda'); sink = torch.zeros(4096, dtype=torch.int32, device='cuda')
fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda'); z = torch.zeros(1, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
PN = {0: "TMA", 1: "cp.async warp", 2: "cp.async prologue + TMA", 3: "TMA head 6K"}
gz = graph(lambda: z.add_(1))
for mb in (28, 50):
    for ns, cb in ((16, 6 << 10), (4, 24 << 10), (2, 48 << 10)):
        nch = max(ns, round((mb << 20) / (G * cb)))
        gs = {pp: graph(lambda pp=pp: ext.rp_run(buf, G, nch, cb, ns, pp, ts, sink)) for pp in PN}
        res = {pp: ([], []) for pp in PN}; tz = []
        for r in range(41):
            order = list(PN) if r % 2 == 0 else list(reversed(list(PN)))
            for pp in order + ['z']:
                fl.sum(); ts.zero_()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); (gz if pp == 'z' else gs[pp]).replay(); b.record(); torch.cuda.synchronize()
                t = a.elapsed_time(b) * 1e3
                if pp == 'z': tz.append(t); continue
                v = ts.view(G, 3).double(); s0 = v[:, 0].min()
                res[pp][0].append(t); res[pp][1].append(float(((v[:, 1] - s0) / 1e3).median()))
        fz = statistics.median(tz)
        print(f"{mb} MB {ns:2d} x {cb >> 10:2d} KB: " + " | ".join(f"{PN[pp]} {statistics.median(res[pp][0]) - fz:5.2f} (c0 {statistics.median(res[pp][1]):4.2f})" for pp in PN), flush=True)
