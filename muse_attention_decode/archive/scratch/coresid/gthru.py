# Per-SM gather throughput: cp.async (LDGSTS) 16 B vs register loads (LDG.128) + st.shared, random 128 B lines.
# 132 CTAs x 256 threads (8 warps); each warp instruction covers 4 random 128 B lines (8 lanes x 16 B per line).
# Each thread issues NB loads per batch into a ring in shared memory, waits for the batch, repeats R batches.
# Footprint: L2-resident (8 MB pool, warmed) or DRAM (2 GB pool, cold). Reports GB/s per SM and aggregate TB/s.
import os, torch
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
template <int MODE, int NB>   // MODE 0: cp.async.cg 16 B; 1: ld.global.nc.v4 + st.shared.v4; 2: ld.global.cg.v4 (register only, summed)
__global__ void __launch_bounds__(256, 1) k(const uint8_t* pool, unsigned long long nlines, int R, unsigned long long* out) {
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  unsigned x = blockIdx.x * 2654435761u + warp * 40503u + 7u;
  uint32_t acc = 0;
  const unsigned long long t0 = clock64();
  for (int r = 0; r < R; r++) {
    uint4 v[NB];
    #pragma unroll
    for (int j = 0; j < NB; j++) {
      x = x * 1664525u + 1013904223u;
      const unsigned line = (x * 4u + (unsigned)(lane >> 3)) & (unsigned)(nlines - 1);   // 4 lines per warp instruction (pow2 pool)
      const uint8_t* g = pool + (size_t)line * 128 + (lane & 7) * 16;
      const uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + ((size_t)(j * 256 + tid) * 16));
      if (MODE == 0) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(g) : "memory");
      else if (MODE == 1) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[j].x), "=r"(v[j].y), "=r"(v[j].z), "=r"(v[j].w) : "l"(g));
      else asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[j].x), "=r"(v[j].y), "=r"(v[j].z), "=r"(v[j].w) : "l"(g));
    }
    if (MODE == 0) { asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory"); }
    else if (MODE == 1) {
      #pragma unroll
      for (int j = 0; j < NB; j++) {
        const uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + ((size_t)(j * 256 + tid) * 16));
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(d), "r"(v[j].x), "r"(v[j].y), "r"(v[j].z), "r"(v[j].w) : "memory");
      }
    } else {
      #pragma unroll
      for (int j = 0; j < NB; j++) acc += v[j].x ^ v[j].w;
    }
    __syncthreads();
  }
  const unsigned long long t1 = clock64();
  if (tid == 0) out[blockIdx.x] = t1 - t0;
  if (acc == 0x12345678u) out[200] = acc;
}
void run(torch::Tensor pool, int64_t nlines, int64_t R, torch::Tensor out, int64_t mode, int64_t nb, int64_t grid) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const int smem = 16 * 256 * 16;
  #define L(M, N) { cudaFuncSetAttribute(k<M, N>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
    k<M, N><<<(int)grid, 256, smem, s>>>((const uint8_t*)pool.data_ptr(), (unsigned long long)nlines, (int)R, (unsigned long long*)out.data_ptr()); }
  if (mode == 0) { if (nb == 4) L(0, 4) else if (nb == 8) L(0, 8) else L(0, 16) }
  else if (mode == 1) { if (nb == 4) L(1, 4) else if (nb == 8) L(1, 8) else L(1, 16) }
  else { if (nb == 4) L(2, 4) else if (nb == 8) L(2, 8) else L(2, 16) }
}
"""
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("attn_gthru_probe_v3", cpp_sources="void run(torch::Tensor pool, int64_t nlines, int64_t R, torch::Tensor out, int64_t mode, int64_t nb, int64_t grid);",
                cuda_sources=CUDA, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
big = torch.randint(0, 255, (2 << 30,), dtype=torch.uint8, device=dev)
out = torch.zeros(256, dtype=torch.int64, device=dev)
flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
clk = torch.cuda.get_device_properties(0).clock_rate * 1e3   # Hz (max)
GRID = int(os.environ.get("GRID", "132"))
print(f"GRID {GRID} CTAs; SM clock (max) {clk / 1e9:.2f} GHz; random 128 B lines; per-SM bytes per clock (median over 132 CTAs, 3 reps)")
for fp, nl in (("L2 (8 MB pool)", (8 << 20) // 128),) + ((("DRAM (2 GB pool)", (2 << 30) // 128),) if GRID == 132 else (("DRAM (2 GB pool)", (2 << 30) // 128),)):
    for mode, name in ((0, "cp.async.cg 16B"), (1, "LDG.128 + STS"), (2, "LDG.128 reg only")):
        row = []
        for nb in (4, 8, 16):
            R = 64
            v = []
            for rep in range(3):
                if nl < 1000000:
                    m.run(big, nl, R, out, mode, nb, GRID)   # warm the pool into L2
                else:
                    flush.fill_(rep)
                torch.cuda.synchronize()
                m.run(big, nl, R, out, mode, nb, GRID); torch.cuda.synchronize()
                cyc = out[:GRID].double().median().item()
                v.append(R * nb * 256 * 16 / cyc)
            v.sort()
            bpc = v[1]
            row.append(f"NB {nb:2d} ({nb * 4} KB in flight): {bpc:5.1f} B/clk = {bpc * clk * GRID / 1e12:4.2f} TB/s")
        print(f"{fp:16s} {name:17s} | " + " | ".join(row), flush=True)
