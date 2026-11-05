"""L2 fp32 reduction throughput: 132 CTAs each add T x 16 KB of partials into y[P][4096] (CTAs sharing an expert hit
the same addresses). Modes: 0 scalar red.global.add.f32 (8 lanes x 4 B per sector per instruction, mma-C layout),
1 red.global.add.v4.f32 (each lane 16 B), 2 cp.reduce.async.bulk 2 KB per warp-column (smem staged).
Reports kernel time (cudaEvent, cold L2 via flush) minus an empty-kernel baseline."""
import fcntl, torch, statistics
from torch.utils.cpp_extension import load_inline
SRC = r'''
#include <torch/extension.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__global__ void __launch_bounds__(256, 1) k(float* y, int mode, int T, int ncta_per_e, int doit) {
  extern __shared__ __align__(128) float stg[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const int e = blockIdx.x / ncta_per_e;            // expert of this CTA
  float* ye = y + (size_t)e * T * 4096;
  float acc[32][4];
#pragma unroll
  for (int i = 0; i < 32; i++) for (int q = 0; q < 4; q++) acc[i][q] = 1e-3f * (i + q + lane);
  if (!doit) { if (acc[3][1] == 12345.f) y[0] = 1.f; return; }
  const int r0 = warp * 512;
  if (mode == 0) {
#pragma unroll
    for (int i = 0; i < 32; i++) {
      const int r = r0 + 16 * i + g;
      const int ca = 2 * c, cb = ca + 1;
      if (ca < T) { atomicAdd(ye + (size_t)ca * 4096 + r, acc[i][0]); atomicAdd(ye + (size_t)ca * 4096 + r + 8, acc[i][2]); }
      if (cb < T) { atomicAdd(ye + (size_t)cb * 4096 + r, acc[i][1]); atomicAdd(ye + (size_t)cb * 4096 + r + 8, acc[i][3]); }
    }
  } else if (mode == 1) {
    // gather: per column j, 4 consecutive rows into one lane via smem staging, then v4 reds (512 rows = 128 v4 / warp)
    float* s = stg + warp * 512;
    for (int j = 0; j < T; j++) {
      const int cq = j >> 1, h = j & 1;
      if (c == cq) {
#pragma unroll
        for (int i = 0; i < 32; i++) { s[16 * i + g] = acc[i][h]; s[16 * i + g + 8] = acc[i][2 + h]; }
      }
      __syncwarp();
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int v = q * 32 + lane;  // float4 index within 512 rows
        const float4 a = reinterpret_cast<const float4*>(s)[v];
        float* dst = ye + (size_t)j * 4096 + r0 + 4 * v;
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w) : "memory");
      }
      __syncwarp();
    }
  } else {
    float* s = stg + warp * 512 * 8;
    for (int j = 0; j < T; j++) {
      const int cq = j >> 1, h = j & 1;
      if (c == cq) {
#pragma unroll
        for (int i = 0; i < 32; i++) { s[j * 512 + 16 * i + g] = acc[i][h]; s[j * 512 + 16 * i + g + 8] = acc[i][2 + h]; }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) {
      for (int j = 0; j < T; j++)
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 2048;" :: "l"(ye + (size_t)j * 4096 + r0), "r"(smem_u32(s + j * 512)) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  }
}
void run(torch::Tensor y, int64_t mode, int64_t T, int64_t ncta_per_e, int64_t doit) {
  const int smem = 8 * 512 * 8 * 4;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<<<132, 256, smem>>>(y.data_ptr<float>(), (int)mode, (int)T, (int)ncta_per_e, (int)doit);
}
'''
m = load_inline("redbw2", cpp_sources="void run(torch::Tensor y, int64_t mode, int64_t T, int64_t ncta_per_e, int64_t doit);",
                cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
y = torch.zeros(132 * 8 * 4096, dtype=torch.float32, device="cuda")
def tm(mode, T, npe, doit):
    ts = []
    for rep in range(25):
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); m.run(y, mode, T, npe, doit); b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)
base = tm(0, 1, 44, 0)
print(f"{torch.cuda.get_device_name()}: empty kernel {base:.2f} us")
for npe in (44, 15, 1):
    for T in (1, 2, 4, 8):
        r = [tm(md, T, npe, 1) - base for md in (0, 1, 2)]
        mb = 132 * T * 16 / 1024
        print(f"CTAs/expert {npe:3d} T {T}: {mb:5.1f} MB partials | scalar {r[0]:6.2f} us  v4 {r[1]:6.2f} us  bulk {r[2]:6.2f} us", flush=True)
