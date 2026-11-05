"""Ring depth vs bandwidth vs probe latency. Per SM: thread 0 streams per_sm bytes through `slots` x `stage` (TMA bulk),
warp 1 waits/releases each stage; warp 2 probes: every ~1.5 us it loads one 16-B line that is L2-resident (read
before the stream) and one cold line (never touched), timing each with globaltimer. Cold L2 each rep (flush)."""
import torch, statistics, sys, fcntl
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ volatile int g_stop;
__global__ void stream(const uint8_t* buf, long long per_sm, int stage, int slots, const int4* hot, const int4* cold,
                       unsigned long long* tr, unsigned* lat, int nprobe, int pfd) {
  extern __shared__ __align__(128) unsigned char sm[];
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t bars = base + slots * stage;
  __shared__ int done;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    done = 0;
    for (int s = 0; s < slots; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (slots + s) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const long long n = per_sm / stage;
  const uint8_t* my = buf + (long long)blockIdx.x * per_sm;
  if (warp == 0 && lane == 0) {
    tr[blockIdx.x * 2 + 0] = gtime();
    if (pfd > 0)
      for (long long j = 0; j < pfd && j < n; j++)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(my + j * stage), "r"(stage) : "memory");
    for (long long i = 0; i < n; i++) {
      const int s = i % slots; const uint32_t par = ((i / slots) & 1) ^ 1;
      mbar_wait(bars + (slots + s) * 8, par);
      if (pfd > 0 && i + pfd < n)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(my + (i + pfd) * stage), "r"(stage) : "memory");
      mbar_expect_tx(bars + s * 8, stage);
      for (int off = 0; off < stage; off += 18432) tma_load(base + s * stage + off, my + i * stage + off, min(18432, stage - off), bars + s * 8);
    }
  } else if (warp == 1 && lane == 0) {
    for (long long i = 0; i < n; i++) {
      const int s = i % slots; const uint32_t par = (i / slots) & 1;
      mbar_wait(bars + s * 8, par);
      mbar_arrive(bars + (slots + s) * 8);
    }
    tr[blockIdx.x * 2 + 1] = gtime();
    *(volatile int*)&done = 1;
  } else if (warp == 2 && lane == 0) {
    const unsigned long long t0 = gtime();
    int k = 0;
    while (k < nprobe && !*(volatile int*)&done) {
      unsigned long long ts = gtime();
      if (ts - t0 < 3000 + 1500ull * k) continue;
      const int4* hp = hot + (blockIdx.x * 64 + k) * 8;
      const int4* cp = cold + (blockIdx.x * 64 + k) * 8;
      int4 v;
      unsigned long long a = gtime();
      asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(hp) : "memory");
      if (v.x == 12345) lat[0] = 1;
      unsigned long long b = gtime();
      asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(cp) : "memory");
      if (v.x == 12345) lat[0] = 1;
      unsigned long long c = gtime();
      lat[(blockIdx.x * 64 + k) * 2 + 0] = (unsigned)(b - a);
      lat[(blockIdx.x * 64 + k) * 2 + 1] = (unsigned)(c - b);
      k++;
    }
  }
}
void run(torch::Tensor buf, long long per_sm, int stage, int slots, torch::Tensor hot, torch::Tensor cold, torch::Tensor tr, torch::Tensor lat, int nprobe, int pfd) {
  const int smem = slots * stage + 2 * slots * 8;
  cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  stream<<<132, 96, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)buf.data_ptr(), per_sm, stage, slots,
     (const int4*)hot.data_ptr(), (const int4*)cold.data_ptr(), (unsigned long long*)tr.data_ptr(), (unsigned*)lat.data_ptr(), nprobe, pfd);
}
'''
mod = load_inline('depth_lat2', 'void run(torch::Tensor buf, long long per_sm, int stage, int slots, torch::Tensor hot, torch::Tensor cold, torch::Tensor tr, torch::Tensor lat, int nprobe, int pfd);',
                  cuda_sources=[src], functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
per_sm = int(sys.argv[1]) * 1024 if len(sys.argv) > 1 else 1440 * 1024
buf = torch.randint(0, 255, (132 * per_sm + 4096,), dtype=torch.uint8, device='cuda')
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
hot = torch.ones(132 * 64 * 8 * 4, dtype=torch.int32, device='cuda')
cold = torch.ones(132 * 64 * 8 * 4, dtype=torch.int32, device='cuda')
tr = torch.zeros(132 * 2, dtype=torch.int64, device='cuda')
lat = torch.zeros(132 * 64 * 2, dtype=torch.int32, device='cuda')
CFG = [(36864, 4, 0), (36864, 3, 0), (36864, 2, 0), (18432, 4, 0), (18432, 2, 0), (36864, 1, 0),
       (36864, 1, 2), (36864, 1, 4), (36864, 2, 2), (36864, 2, 4), (36864, 2, 6), (18432, 2, 4), (18432, 2, 8)]
if len(sys.argv) > 2: CFG = CFG[int(sys.argv[2]):]
for stage, slots, pfd in CFG:
    bws, lh, lc = [], [], []
    for rep in range(5):
        flush.sum(); hot.sum()  # hot lines into L2 (cold stays cold)
        cold.add_(0)  # writes... keep cold out of L2: re-flush below
        flush.sum(); hot.sum()
        lat.zero_()
        nprobe = 64
        mod.run(buf, per_sm, stage, slots, hot, cold, tr, lat, nprobe, pfd)
        torch.cuda.synchronize()
        t = tr.view(132, 2).double()
        span = (t[:, 1].max() - t[:, 0].min()).item()
        bws.append(132 * per_sm / span)
        l = lat.view(132, 64, 2).double()
        h = l[:, :, 0][l[:, :, 0] > 0]; c = l[:, :, 1][l[:, :, 1] > 0]
        if h.numel(): lh.append(h.median().item())
        if c.numel(): lc.append(c.median().item())
    print(f"stage {stage//1024:3d}KB x {slots} pf {pfd}  in-flight {stage*slots//1024:4d}KB/SM: BW {statistics.median(bws)/1e3:5.3f} TB/s  "
          f"probe L2-hit {statistics.median(lh) if lh else 0:6.0f} ns  DRAM-miss {statistics.median(lc) if lc else 0:6.0f} ns", flush=True)
