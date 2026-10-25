import os, sys, statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

template <int UNROLL>
__global__ void __launch_bounds__(512) bw_ldg(const uint4* __restrict__ src, size_t n16, uint32_t* out) {
  size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  uint32_t acc = 0;
  size_t i = tid;
  for (; i + (UNROLL - 1) * stride < n16; i += UNROLL * stride) {
    uint4 v[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; u++) {
      const uint4* p = src + i + u * stride;
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p));
    }
#pragma unroll
    for (int u = 0; u < UNROLL; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  for (; i < n16; i += stride) { uint4 v = src[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x12345678u) out[0] = acc;
}

// Contiguous chunk per CTA (like a stream-K weight stream), LDG version.
template <int UNROLL>
__global__ void __launch_bounds__(512) bw_ldg_chunk(const uint4* __restrict__ src, size_t n16, uint32_t* out) {
  size_t per = (n16 + gridDim.x - 1) / gridDim.x;
  size_t beg = blockIdx.x * per, end = min(n16, beg + per);
  uint32_t acc = 0;
  size_t i = beg + threadIdx.x;
  size_t stride = blockDim.x;
  for (; i + (UNROLL - 1) * stride < end; i += UNROLL * stride) {
    uint4 v[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; u++) {
      const uint4* p = src + i + u * stride;
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p));
    }
#pragma unroll
    for (int u = 0; u < UNROLL; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  for (; i < end; i += stride) { uint4 v = src[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x12345678u) out[0] = acc;
}

// TMA bulk: one producer thread per CTA streams the CTA's contiguous range through a ring of
// STAGES x CHUNK bytes; consumer warps read each chunk from shared memory.
__global__ void bw_tma(const uint8_t* __restrict__ src, size_t nbytes, int chunk, int stages, uint32_t* out) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = (uint64_t*)smem;
  uint64_t* empty = full + 32;
  uint8_t* ring = smem + 1024;
  size_t per = (nbytes + gridDim.x - 1) / gridDim.x;
  per = (per + 15) & ~(size_t)15;
  size_t beg = blockIdx.x * per;
  size_t end = min(nbytes, beg + per);
  int nchunks = (end > beg) ? (int)((end - beg + chunk - 1) / chunk) : 0;
  int nconsumer_warps = blockDim.x / 32 - 1;
  if (threadIdx.x == 0) {
    for (int s = 0; s < stages; s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(&full[s])), "r"(1));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(&empty[s])), "r"(nconsumer_warps));
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (warp == nconsumer_warps) {
    if (lane == 0) {
      for (int c = 0; c < nchunks; c++) {
        int s = c % stages;
        uint32_t ph = (c / stages) & 1;
        if (c >= stages) {
          // wait for consumers to free slot s (phase of previous use)
          uint32_t done = 0;
          while (!done) {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                         : "=r"(done) : "r"(smem_u32(&empty[s])), "r"(ph ^ 1));
          }
        }
        size_t off = beg + (size_t)c * chunk;
        uint32_t bytes = (uint32_t)min((size_t)chunk, end - off);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&full[s])), "r"(bytes));
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(smem_u32(ring + (size_t)s * chunk)), "l"(src + off), "r"(bytes), "r"(smem_u32(&full[s])) : "memory");
      }
    }
  } else {
    uint32_t acc = 0;
    for (int c = 0; c < nchunks; c++) {
      int s = c % stages;
      uint32_t ph = (c / stages) & 1;
      uint32_t done = 0;
      while (!done) {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done) : "r"(smem_u32(&full[s])), "r"(ph));
      }
      const uint4* p = (const uint4*)(ring + (size_t)s * chunk);
      for (int i = warp * 32 + lane; i < chunk / 16; i += nconsumer_warps * 32) {
        uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w;
      }
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[s])));
    }
    if (acc == 0x12345678u) out[0] = acc;
  }
}

void run_ldg(torch::Tensor src, int64_t nbytes, int64_t grid, int64_t block, int64_t unroll, torch::Tensor out) {
  auto st = at::cuda::getCurrentCUDAStream();
  size_t n16 = nbytes / 16;
  const uint4* p = (const uint4*)src.data_ptr();
  uint32_t* o = (uint32_t*)out.data_ptr();
  if (unroll == 2) bw_ldg<2><<<grid, block, 0, st>>>(p, n16, o);
  else if (unroll == 4) bw_ldg<4><<<grid, block, 0, st>>>(p, n16, o);
  else if (unroll == 8) bw_ldg<8><<<grid, block, 0, st>>>(p, n16, o);
  else bw_ldg<16><<<grid, block, 0, st>>>(p, n16, o);
}
void run_ldg_chunk(torch::Tensor src, int64_t nbytes, int64_t grid, int64_t block, int64_t unroll, torch::Tensor out) {
  auto st = at::cuda::getCurrentCUDAStream();
  size_t n16 = nbytes / 16;
  const uint4* p = (const uint4*)src.data_ptr();
  uint32_t* o = (uint32_t*)out.data_ptr();
  if (unroll == 2) bw_ldg_chunk<2><<<grid, block, 0, st>>>(p, n16, o);
  else if (unroll == 4) bw_ldg_chunk<4><<<grid, block, 0, st>>>(p, n16, o);
  else if (unroll == 8) bw_ldg_chunk<8><<<grid, block, 0, st>>>(p, n16, o);
  else bw_ldg_chunk<16><<<grid, block, 0, st>>>(p, n16, o);
}
void run_tma(torch::Tensor src, int64_t nbytes, int64_t grid, int64_t block, int64_t chunk, int64_t stages, torch::Tensor out) {
  auto st = at::cuda::getCurrentCUDAStream();
  int smem = 1024 + chunk * stages;
  cudaFuncSetAttribute(bw_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  bw_tma<<<grid, block, smem, st>>>((const uint8_t*)src.data_ptr(), nbytes, chunk, stages, (uint32_t*)out.data_ptr());
}
"""
CPP = """
void run_ldg(torch::Tensor src, int64_t nbytes, int64_t grid, int64_t block, int64_t unroll, torch::Tensor out);
void run_ldg_chunk(torch::Tensor src, int64_t nbytes, int64_t grid, int64_t block, int64_t unroll, torch::Tensor out);
void run_tma(torch::Tensor src, int64_t nbytes, int64_t grid, int64_t block, int64_t chunk, int64_t stages, torch::Tensor out);
"""
ext = load_inline("bw_bench", cpp_sources=CPP, cuda_sources=SRC, functions=["run_ldg", "run_ldg_chunk", "run_tma"],
                  extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)

FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def flush(): FL.sum()

def time_graph(fn, reps=40):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    ev = []
    for _ in range(reps):
        flush()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ev.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev)

buf = torch.randint(0, 255, (80 << 20,), dtype=torch.uint8, device="cuda")
out = torch.zeros(4, dtype=torch.int32, device="cuda")
x = torch.zeros(1, device="cuda")
fixed = time_graph(lambda: x.add_(1), reps=200)
print(f"fixed {fixed:.2f}")
sizes_mb = [float(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [6.3, 8.4, 12.6, 16.8, 28.3, 37.7, 50.3, 67.1]
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    fixed = time_graph(lambda: x.add_(1), reps=200)
    for mb in sizes_mb:
        nb = int(mb * 1e6) // 16 * 16
        res = []
        for grid, block, unroll in [(132, 512, 4), (132, 512, 8), (264, 512, 4), (132, 1024, 4) if False else (264, 256, 8), (528, 256, 4)]:
            t = time_graph(lambda: ext.run_ldg(buf, nb, grid, block, unroll, out)) - fixed
            res.append((f"ldg g{grid} b{block} u{unroll}", t))
        for grid, block, unroll in [(132, 512, 4), (132, 512, 8), (132, 256, 8)]:
            t = time_graph(lambda: ext.run_ldg_chunk(buf, nb, grid, block, unroll, out)) - fixed
            res.append((f"ldgchunk g{grid} b{block} u{unroll}", t))
        for chunk, stages, block in [(16384, 8, 160), (32768, 6, 160), (16384, 12, 160), (8192, 16, 288), (32768, 4, 288)]:
            t = time_graph(lambda: ext.run_tma(buf, nb, 132, block, chunk, stages, out)) - fixed
            res.append((f"tma c{chunk} s{stages} b{block}", t))
        best = min(res, key=lambda r: r[1])
        print(f"{mb:6.1f} MB floor@3.35TB/s {mb/3.35:6.2f} us | " + " | ".join(f"{n}: {t:.2f}" for n, t in res))
        print(f"        best {best[0]} {best[1]:.2f} us -> {mb/best[1]:.2f} TB/s")
