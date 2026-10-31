# Gather issue throughput per SM: random 128-byte rows from a 200 MB pool, cold L2. Modes: all rows by 16-byte cp.async
# (8 lanes per row), all rows by cp.async.bulk (one 128 B copy per row), half / half concurrently (warps 0-3 cp.async,
# warp 4 bulk). clock64: issue done (max over warps) and all landed.
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned su(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__global__ void gi(const unsigned char* pool, const int* idx, long long* out, int nrows, int mode) {
  extern __shared__ __align__(128) unsigned char sm[];
  __shared__ __align__(8) unsigned long long bar;
  __shared__ long long tiss[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int* ix = idx + blockIdx.x * nrows;
  int nb = mode == 0 ? 0 : (mode == 1 ? nrows : nrows / 2);   // rows by bulk copy: the last nb
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(su(&bar)));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(&bar)), "r"((unsigned)(nb * 128)) : "memory");
  }
  __syncthreads();
  const long long t0 = clock64();
  const int na = nrows - nb;
  if (warp < 4) {   // cp.async rows [0, na): 8 lanes per row, 16 rows per warp-pass over 4 warps
    for (int k = tid; k < na * 8; k += 128) {
      const int r = k >> 3, c = k & 7;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(sm + r * 128 + c * 16)), "l"(pool + (size_t)ix[r] * 128 + c * 16) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  } else {          // bulk rows [na, nrows): warp 4's lanes
    for (int r = na + lane; r < nrows; r += 32)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];\n"
                   :: "r"(su(sm + r * 128)), "l"(pool + (size_t)ix[r] * 128), "r"(su(&bar)) : "memory");
  }
  const long long t1 = clock64();
  if (lane == 0) tiss[warp] = t1 - t0;
  if (warp < 4) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  else { unsigned done = 0; while (!done) asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], 0;\nselp.u32 %0, 1, 0, P1;\n}\n" : "=r"(done) : "r"(su(&bar)) : "memory"); }
  __syncthreads();
  const long long t2 = clock64();
  if (tid == 0) {
    long long mi = 0; for (int w = 0; w < 5; w++) mi = tiss[w] > mi ? tiss[w] : mi;
    out[blockIdx.x * 2] = mi; out[blockIdx.x * 2 + 1] = t2 - t0;
  }
}
void run(torch::Tensor pool, torch::Tensor idx, torch::Tensor out, int nrows, int mode, int nblk) {
  const int smem = nrows * 128;
  cudaFuncSetAttribute(gi, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  gi<<<nblk, 160, smem, at::cuda::getCurrentCUDAStream()>>>(pool.data_ptr<unsigned char>(), idx.data_ptr<int>(), (long long*)out.data_ptr(), nrows, mode);
}
"""
m = load_inline("gi_t1", cpp_sources="void run(torch::Tensor pool, torch::Tensor idx, torch::Tensor out, int nrows, int mode, int nblk);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
NP = 1600000
pool = torch.randint(0, 255, (NP * 128,), dtype=torch.uint8, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
out = torch.zeros(264 * 2, dtype=torch.int64, device="cuda")
for nrows in (256, 512, 1024):
    for nblk in (132, 264):
        idx = torch.randint(0, NP, (nblk * nrows,), dtype=torch.int32, device="cuda")
        for mode in (0, 1, 2):
            res = []
            for r in range(15):
                FL.sum(); torch.cuda.synchronize()
                m.run(pool, idx, out, nrows, mode, nblk); torch.cuda.synchronize()
                o = out[:2 * nblk].view(nblk, 2).cpu().double()
                res.append((o[:, 0].median().item(), o[:, 1].median().item(), o[:, 1].max().item()))
            print(f"rows/CTA {nrows:5d} ({nrows * 128 // 1024:3d} KB) CTAs {nblk}: {['cp.async  ', 'bulk      ', 'half/half '][mode]} issue {statistics.median(x[0] for x in res):6.0f}  landed p50 {statistics.median(x[1] for x in res):6.0f} max {statistics.median(x[2] for x in res):6.0f} clk")
