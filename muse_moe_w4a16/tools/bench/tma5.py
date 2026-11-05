"""TMA streaming of W-stage shaped data: per stage, 8 rows (m-tiles, 36864 B apart) x KG granules (1152 B each).
mode 0: 8 bulk copies per stage (current kernel), mode 1: one 3-D tensor-map copy per stage, mode 2: one contiguous
bulk copy of the same size (layout-changed reference). All 132 SMs stream U units of 8 rows x full K."""
import os, statistics, fcntl
import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ void tma_load3(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               ::"r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory"); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
constexpr int GR = 1152;
__global__ void stream(const uint8_t* buf, const __grid_constant__ CUtensorMap tm, int units, int kg, int slots, int mode,
                       unsigned long long* tr) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int stage = 8 * kg * GR;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t bars = base + slots * stage;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < slots; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (slots + s) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int nst = 32 / kg, n = units * nst;
  if (warp == 0 && lane == 0) {
    tr[blockIdx.x * 4 + 0] = gtime();
    for (int i = 0; i < n; i++) {
      const int s = i % slots; const uint32_t par = ((i / slots) & 1) ^ 1;
      const int u = i / nst, st = i % nst;
      const long long row0 = ((long long)blockIdx.x * units + u) * 8;
      mbar_wait(bars + (slots + s) * 8, par);
      mbar_expect_tx(bars + s * 8, stage);
      if (mode == 0) {
        for (int r = 0; r < 8; r++)
          tma_load(base + s * stage + r * kg * GR, buf + (row0 + r) * 32 * GR + st * kg * GR, kg * GR, bars + s * 8);
      } else if (mode == 1) {
        tma_load3(base + s * stage, &tm, 0, st * kg, (int)row0, bars + s * 8);
      } else {
        tma_load(base + s * stage, buf + row0 * 32 * GR + (long long)st * stage, stage, bars + s * 8);
      }
    }
  } else if (warp == 1 && lane == 0) {
    for (int i = 0; i < n; i++) {
      const int s = i % slots; const uint32_t par = (i / slots) & 1;
      mbar_wait(bars + s * 8, par);
      if (i == 0) tr[blockIdx.x * 4 + 1] = gtime();
      mbar_arrive(bars + (slots + s) * 8);
    }
    tr[blockIdx.x * 4 + 2] = gtime();
  }
}
static CUtensorMap g_tm;
static void* g_tm_ptr = nullptr;
static int g_tm_kg = -1;
void run(torch::Tensor buf, int64_t units, int64_t kg, int64_t slots, int64_t mode, torch::Tensor tr, int64_t grid) {
  if (g_tm_ptr != buf.data_ptr() || g_tm_kg != kg) {
    PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
    const long long rows = buf.numel() / (32 * GR);
    cuuint64_t dims[3] = {GR / 8, 32, (cuuint64_t)rows};
    cuuint64_t strides[2] = {GR, 32 * GR};
    cuuint32_t box[3] = {GR / 8, (cuuint32_t)kg, 8};
    cuuint32_t es[3] = {1, 1, 1};
    CUresult r = enc(&g_tm, CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, buf.data_ptr(), dims, strides, box, es,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
    g_tm_ptr = buf.data_ptr(); g_tm_kg = kg;
  }
  const int stage = 8 * kg * GR;
  int smem = slots * stage + 2 * slots * 8;
  cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  stream<<<grid, 64, smem, at::cuda::getCurrentCUDAStream()>>>(buf.data_ptr<uint8_t>(), g_tm, units, kg, slots, mode,
                                                               (unsigned long long*)tr.data_ptr());
}
"""


def build():
    return load_inline("tma5_bench", cpp_sources="void run(torch::Tensor buf, int64_t units, int64_t kg, int64_t slots, int64_t mode, torch::Tensor tr, int64_t grid);",
                       cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def bench(m, flush, units=8, configs=None, out=print):
    G = 132
    buf = torch.empty(G * units * 8 * 32 * 1152, dtype=torch.uint8, device="cuda")
    tr = torch.zeros(G * 4, dtype=torch.int64, device="cuda")
    configs = configs or [(4, 4, 2), (1, 4, 0), (1, 4, 1), (1, 4, 2), (2, 4, 0), (2, 4, 1), (2, 4, 2), (1, 8, 0), (1, 8, 1),
                          (2, 6, 1), (4, 4, 1)]
    per_sm = units * 8 * 32 * 1152
    for kg, slots, mode in configs:
        res = []
        for rep in range(5):
            flush.sum()
            m.run(buf, units, kg, slots, mode, tr, G)
            torch.cuda.synchronize()
            t = tr.view(G, 4).cpu()
            t0 = int(t[:, 0].min())
            res.append((float((t[:, 2] - t0).max()) / 1e3, float((t[:, 1] - t0).float().median()) / 1e3))
        last = statistics.median(r[0] for r in res)
        first = statistics.median(r[1] for r in res)
        out(f"tma5 kg {kg} slots {slots} mode {['8 bulk', 'tensor3d', 'contig'][mode]:8s} stage {8 * kg * 1152:6d} B: "
            f"{G * per_sm / last / 1e6:5.2f} TB/s, first data {first:5.2f} us")


if __name__ == "__main__":
    m = build()
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
    bench(m, flush)
