"""Does latency-critical data reach a weight-streaming SM faster through a cluster peer (DSMEM) than through the SM's
own loads (which wait behind its in-flight TMA bytes)?  Clusters of CS CTAs (1 per SM); ranks in STREAM_MASK run a TMA
ring (slots x 36 KB, cold DRAM, all of them at once); the last rank is the helper (no stream) unless it is in the mask.
Every streamer's probe warp, every ~2 us, times one of:
  mode 0 SELF   : its own ld.global.cg of a 16-B L2-resident line
  mode 1 PEER16 : request (remote mbarrier arrive) -> helper ld.global.cg 16 B (L2 hit) -> st.async 16 B + complete_tx
                  into the streamer's smem -> streamer's mbarrier completes
  mode 2 PEERSM : as 1 but the helper pushes from registers (no global load): the DSMEM path alone
  mode 3 PEERBULK: request -> helper issues cp.async.bulk global -> STREAMER's smem (8 KB, L2-resident source,
                  complete_tx on the streamer's mbarrier)
  mode 4 SELFBULK: the streamer's own cp.async.bulk of the same 8 KB (L2-resident) into its smem
  mode 5 HELPERLD: the helper times its own 16-B L2-hit load (quiet SM, neighbours streaming)
usage: python bench/dsmem_fifo.py [CS] [slots]"""
import torch, statistics, sys, fcntl
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ void mbar_wait_cl(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void remote_arrive(uint32_t cl_bar) { asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(cl_bar) : "memory"); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned cl_rank() { unsigned r; asm volatile("mov.u32 %0, %cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cl_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }

// smem: [ring slots*STAGE][bulk dst 8 KB][bars: full[slots], empty[slots], resp, req[8]]
constexpr int STAGE = 36864, BULK = 8192;
__global__ void kern(const uint8_t* buf, long long per_sm, int slots, int cs, int smask, int mode,
                     const int4* hot, const uint8_t* hotbulk, unsigned long long* tr, unsigned* lat, int nprobe) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t bdst = base + slots * STAGE;
  const uint32_t bars = bdst + BULK;
  const uint32_t resp = bars + 2 * slots * 8, req0 = resp + 8;
  volatile int* done = reinterpret_cast<volatile int*>(sm + slots * STAGE + BULK + (2 * slots + 10) * 8);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned rank = cl_rank();
  const int helper = cs - 1;
  const bool streams = (smask >> rank) & 1;
  if (threadIdx.x == 0) {
    *done = 0;
    for (int s = 0; s < slots; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (slots + s) * 8, 1); }
    mbar_init(resp, 1);
    for (int r = 0; r < 8; r++) mbar_init(req0 + r * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cl_sync();
  const long long n = per_sm / STAGE;
  const uint8_t* my = buf + (long long)blockIdx.x * per_sm;
  if (warp == 0 && lane == 0) {
    tr[blockIdx.x * 2 + 0] = gtime();
    if (streams) {
      for (long long i = 0; i < n; i++) {
        const int s = i % slots; const uint32_t par = ((i / slots) & 1) ^ 1;
        mbar_wait(bars + (slots + s) * 8, par);
        mbar_expect_tx(bars + s * 8, STAGE);
        for (int off = 0; off < STAGE; off += 18432) tma_load(base + s * STAGE + off, my + i * STAGE + off, 18432, bars + s * 8);
      }
    }
  } else if (warp == 1 && lane == 0) {
    if (streams) {
      for (long long i = 0; i < n; i++) {
        const int s = i % slots; const uint32_t par = (i / slots) & 1;
        mbar_wait(bars + s * 8, par);
        mbar_arrive(bars + (slots + s) * 8);
      }
    }
    tr[blockIdx.x * 2 + 1] = gtime();
    *done = 1;
  } else if (warp == 2 && lane == 0 && streams && rank != helper) {
    // streamer probe
    const unsigned long long t0 = gtime();
    for (int k = 0; k < nprobe; k++) {
      while (gtime() - t0 < 4000ull + 2000ull * k) {}
      if (*done) break;
      unsigned long long a = gtime(), b = a;
      if (mode == 0) {
        int4 v; const int4* hp = hot + ((blockIdx.x * 64 + k) * 8);
        asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(hp) : "memory");
        if (v.x == 12345) lat[0] = 1;
        b = gtime();
      } else if (mode == 1 || mode == 2) {
        mbar_expect_tx(resp, 16);
        // request: helper's req[rank] barrier (remote arrive, release.cluster)
        remote_arrive(mapa(req0 + rank * 8, helper));
        mbar_wait_cl(resp, k & 1);
        b = gtime();
      } else if (mode == 3) {
        mbar_expect_tx(resp, BULK);
        remote_arrive(mapa(req0 + rank * 8, helper));
        mbar_wait_cl(resp, k & 1);
        b = gtime();
      } else if (mode == 4) {
        mbar_expect_tx(resp, BULK);
        tma_load(bdst, hotbulk + (size_t)((blockIdx.x * 64 + k) % 512) * BULK, BULK, resp);
        mbar_wait(resp, k & 1);
        b = gtime();
      } else { break; }
      lat[blockIdx.x * 64 + k] = (unsigned)(b - a);
    }
  } else if (warp >= 2 && rank == helper && !streams) {
    // helper: warp 2 + r serves streamer rank r (r < helper); mode 5: warp 2 times its own loads
    const int r = warp - 2;
    if (mode == 5) {
      if (r == 0 && lane == 0) {
        const unsigned long long t0 = gtime();
        for (int k = 0; k < nprobe; k++) {
          while (gtime() - t0 < 4000ull + 2000ull * k) {}
          if (*done) break;
          int4 v; const int4* hp = hot + ((blockIdx.x * 64 + k) * 8);
          unsigned long long a = gtime();
          asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(hp) : "memory");
          if (v.x == 12345) lat[0] = 1;
          lat[blockIdx.x * 64 + k] = (unsigned)(gtime() - a);
        }
      }
    } else if (r < helper && ((smask >> r) & 1) && lane == 0) {
      const int cta_r = blockIdx.x - rank + r;  // the streamer's blockIdx (cluster = consecutive blocks)
      for (int k = 0; k < nprobe; k++) {
        // wait for request k (or the streamer to finish: poll done of the streamer is remote; just bound by time)
        bool got = false;
        const unsigned long long tw = gtime();
        while (!got) {
          uint32_t ok;
          asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                       : "=r"(ok) : "r"(req0 + r * 8), "r"((uint32_t)(k & 1)) : "memory");
          got = ok;
          if (!got && gtime() - tw > 400000ull) break;  // streamer finished
        }
        if (!got) break;
        const uint32_t rresp = mapa(resp, r);
        if (mode == 1 || mode == 2) {
          int4 v = make_int4(k, 1, 2, 3);
          if (mode == 1) {
            const int4* hp = hot + ((cta_r * 64 + k) * 8);
            asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(hp) : "memory");
          }
          const uint32_t rdst = mapa(bdst, r);
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                       ::"r"(rdst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rresp) : "memory");
        } else if (mode == 3) {
          const uint32_t rdst = mapa(bdst, r);
          tma_load(rdst, hotbulk + (size_t)((cta_r * 64 + k) % 512) * BULK, BULK, rresp);
        }
      }
    }
  }
  __syncthreads();
  cl_sync();
}
void run(torch::Tensor buf, long long per_sm, int slots, int cs, int smask, int mode, torch::Tensor hot, torch::Tensor hotbulk,
         torch::Tensor tr, torch::Tensor lat, int nprobe) {
  const int smem = slots * STAGE + BULK + (2 * slots + 12) * 8;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(132); cfg.blockDim = dim3(32 * 10); cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)buf.data_ptr(), per_sm, slots, cs, smask, mode,
     (const int4*)hot.data_ptr(), (const uint8_t*)hotbulk.data_ptr(), (unsigned long long*)tr.data_ptr(), (unsigned*)lat.data_ptr(), nprobe);
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
int maxclusters(int slots, int cs) {
  const int smem = slots * STAGE + BULK + (2 * slots + 12) * 8;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(132); cfg.blockDim = dim3(320); cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0; cudaOccupancyMaxActiveClusters(&n, kern, &cfg); return n;
}
'''
mod = load_inline('dsmem_fifo', '''void run(torch::Tensor buf, long long per_sm, int slots, int cs, int smask, int mode, torch::Tensor hot, torch::Tensor hotbulk, torch::Tensor tr, torch::Tensor lat, int nprobe);
int maxclusters(int slots, int cs);''',
                  cuda_sources=[src], functions=['run', 'maxclusters'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
CS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
per_sm = 2880 * 1024
buf = torch.randint(0, 255, (132 * per_sm + 4096,), dtype=torch.uint8, device='cuda')
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
hot = torch.ones(132 * 64 * 8 * 4, dtype=torch.int32, device='cuda')
hotbulk = torch.ones(512 * 8192, dtype=torch.uint8, device='cuda')
tr = torch.zeros(132 * 2, dtype=torch.int64, device='cuda')
lat = torch.zeros(132 * 64, dtype=torch.int32, device='cuda')
slot_list = [int(sys.argv[2])] if len(sys.argv) > 2 else [2, 4, 6]
names = {0: 'SELF ld 16B', 1: 'PEER ld+st.async', 2: 'PEER st.async only', 3: 'PEER bulk 8KB->remote', 4: 'SELF bulk 8KB', 5: 'HELPER own ld'}
for slots in slot_list:
    print(f"CS {CS} slots {slots}: max active clusters {mod.maxclusters(slots, CS)} (need {132 // CS})", flush=True)
    full = (1 << CS) - 1
    help_mask = full & ~(1 << (CS - 1))
    for mode, smask in [(0, full), (0, help_mask), (1, help_mask), (2, help_mask), (3, help_mask), (4, help_mask), (5, help_mask)]:
        bws, ls = [], []
        for rep in range(5):
            flush.sum(); hot.sum(); hotbulk.float().sum()
            lat.zero_()
            mod.run(buf, per_sm, slots, CS, smask, mode, hot, hotbulk, tr, lat, 64)
            torch.cuda.synchronize()
            t = tr.view(132, 2).double()
            nstream = bin(smask).count('1') * (132 // CS)
            span = (t[:, 1].max() - t[:, 0].min()).item()
            bws.append(nstream * per_sm / span / 1e3)
            l = lat.double(); l = l[l > 0]
            if l.numel(): ls.append((l.median().item(), l.quantile(0.9).item()))
        med = statistics.median([a for a, _ in ls]) if ls else 0
        p90 = statistics.median([b for _, b in ls]) if ls else 0
        print(f"  mode {mode} {names[mode]:24s} streamers {bin(smask).count('1')}/{CS}: BW {statistics.median(bws):6.0f} GB/s  "
              f"latency median {med:7.0f} ns  p90 {p90:7.0f} ns", flush=True)
