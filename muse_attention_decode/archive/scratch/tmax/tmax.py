# Per-SM random-row gather throughput: cp.async only vs cp.async + TMA bulk copies for a fraction of the rows (separate engine).
# python tmax.py  -> per config: span, aggregate TB/s, per-SM p50 GB/s, at full grid (132) and partial grid (33 / 66 SMs)
import torch, statistics
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>
// TF: rows r of each 64-row tile with (r & TM) == TM go by TMA bulk copies (TM = 3: 1/4 of rows, TM = 7: 1/8, TM = 0: none)
template <int ST, int TM>
__global__ void __launch_bounds__(128, 1) tmax_kernel(const uint8_t* __restrict__ kp, const uint8_t* __restrict__ vp,
                                                      const int* __restrict__ idx, int W, long long* out) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ __align__(8) uint64_t bar[ST];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int* my = idx + (size_t)blockIdx.x * W;
  unsigned long long t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  const int fc = lane & 7, tk = 4 * warp + (lane >> 3);
  const int nt = W / 64;
  int* sidx = reinterpret_cast<int*>(smem + ST * 64 * 256);
  for (int k = tid; k < W; k += 128) sidx[k] = __ldg(my + k);
  if (tid == 0) for (int s = 0; s < ST; s++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"((uint32_t)__cvta_generic_to_shared(&bar[s])) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  int ntma = 0;
  for (int r = 0; r < 64; r++) if (TM && (r & TM) == TM) ntma++;
  auto issue = [&](int it) {
    if (it >= nt) return;
    uint8_t* st = smem + (it % ST) * 64 * 256;
    const uint32_t mb = (uint32_t)__cvta_generic_to_shared(&bar[it % ST]);
    if (TM) {
      if (tid == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(ntma * 256) : "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
    }
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      const int r = tk + 16 * k;
      const int e = sidx[it * 64 + r];
      const uint32_t dk = (uint32_t)__cvta_generic_to_shared(st + r * 256 + fc * 16);
      if (TM && (r & TM) == TM) {
        if (fc == 0) {
          const uint32_t d0 = (uint32_t)__cvta_generic_to_shared(st + r * 256);
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];" :: "r"(d0), "l"(kp + (size_t)e * 128), "r"(mb) : "memory");
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];" :: "r"(d0 + 128), "l"(vp + (size_t)e * 128), "r"(mb) : "memory");
        }
      } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dk), "l"(kp + (size_t)e * 128 + fc * 16) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dk + 128), "l"(vp + (size_t)e * 128 + fc * 16) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  for (int k = 0; k < ST - 1; k++) issue(k);
  uint32_t acc = 0;
  for (int it = 0; it < nt; it++) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2) : "memory");
    if (TM) {
      const uint32_t mb = (uint32_t)__cvta_generic_to_shared(&bar[it % ST]);
      const uint32_t par = (it / ST) & 1;
      uint32_t ok = 0;
      while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(mb), "r"(par) : "memory");
    }
    __syncthreads();
    acc += *reinterpret_cast<const uint32_t*>(smem + (it % ST) * 64 * 256 + tid * 4);
    __syncthreads();
    issue(it + ST - 1);
    if (it + ST - 1 >= nt) asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  if (tid == 0) {
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    out[3 * blockIdx.x] = smid; out[3 * blockIdx.x + 1] = (long long)(t1 - t0); out[3 * blockIdx.x + 2] = (long long)t0;
  }
  if (acc == 0x12345678u) out[0] = -1;
}
template <int ST, int TM> void go(torch::Tensor kp, torch::Tensor vp, torch::Tensor idx, int64_t W, int64_t nblk, torch::Tensor out) {
  const int smem = 210 * 1024;
  cudaFuncSetAttribute(tmax_kernel<ST, TM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  tmax_kernel<ST, TM><<<(unsigned)nblk, 128, smem>>>(kp.data_ptr<uint8_t>(), vp.data_ptr<uint8_t>(), idx.data_ptr<int>(), (int)W,
                                            reinterpret_cast<long long*>(out.data_ptr<int64_t>()));
}
void launch(torch::Tensor kp, torch::Tensor vp, torch::Tensor idx, int64_t W, int64_t nblk, torch::Tensor out, int64_t st, int64_t tm) {
  if (st == 4) { if (tm == 0) go<4, 0>(kp, vp, idx, W, nblk, out); else if (tm == 3) go<4, 3>(kp, vp, idx, W, nblk, out); else if (tm == 7) go<4, 7>(kp, vp, idx, W, nblk, out); else go<4, 1>(kp, vp, idx, W, nblk, out); }
  else { if (tm == 0) go<8, 0>(kp, vp, idx, W, nblk, out); else if (tm == 3) go<8, 3>(kp, vp, idx, W, nblk, out); else if (tm == 7) go<8, 7>(kp, vp, idx, W, nblk, out); else go<8, 1>(kp, vp, idx, W, nblk, out); }
}
"""
m = load_inline("tmax_bench2", cpp_sources="void launch(torch::Tensor kp, torch::Tensor vp, torch::Tensor idx, int64_t W, int64_t nblk, torch::Tensor out, int64_t st, int64_t tm);",
                cuda_sources=SRC, functions=["launch"], extra_cuda_cflags=["-O2", "-gencode=arch=compute_90a,code=sm_90a"])
nsm = torch.cuda.get_device_properties(0).multi_processor_count
slots = 32 * 86001
kp = torch.randint(0, 255, (slots * 128,), dtype=torch.uint8, device="cuda")
vp = torch.randint(0, 255, (slots * 128,), dtype=torch.uint8, device="cuda")
flush = torch.ones(96 << 20, dtype=torch.float32, device="cuda")
W = 64 * 64
for nblk in (nsm, nsm // 4, nsm // 2):
    idx = torch.randperm(slots, device="cuda")[:nblk * W].to(torch.int32)
    for st in (4, 8):
        for tm in (0, 7, 3, 1):
            out = torch.zeros(3 * nblk, dtype=torch.int64, device="cuda")
            per, tot = [], []
            for rep in range(7):
                flush.sum(); torch.cuda.synchronize()
                m.launch(kp, vp, idx, W, nblk, out, st, tm); torch.cuda.synchronize()
                o = out.view(-1, 3).cpu().tolist()
                t0 = min(x[2] for x in o)
                tot.append(max(x[2] + x[1] for x in o) - t0)
                per.append(statistics.median(x[1] for x in o))
            span = statistics.median(tot); pm = statistics.median(per)
            frac = {0: 0, 7: 1 / 8, 3: 1 / 4, 1: 1 / 2}[tm]
            print(f"CTAs {nblk:3d} ring {st} TMA {frac:5.3f}: span {span / 1000:7.2f} us  agg {nblk * W * 256 / (span * 1e-9) / 1e12:.2f} TB/s  per-CTA p50 {W * 256 / (pm * 1e-9) / 1e9:6.1f} GB/s", flush=True)
