# Per-SM streaming speed: is the CTA spread of small-m kernels structural (some SMs consistently slower, e.g. by GPC
# size) or random per run? 132 CTAs x 512 threads, 150 KB smem (1 CTA / SM), each streams an equal share of a 50 MB
# buffer step-major (step s: CTA b reads chunk s * G + b, 8 KB) with LDG.128; records %smid and globaltimer start / end.
# Cold L2 before each of R runs. Prints per-SM mean end (relative to the run's median end) and the run-to-run
# correlation of the per-SM end ranks. usage (container): python scratch/smspeed/smspeed.py [MB] [runs]
import sys, torch
from torch.utils.cpp_extension import load_inline
MB = float(sys.argv[1]) if len(sys.argv) > 1 else 50.0
R = int(sys.argv[2]) if len(sys.argv) > 2 else 30
MODE = sys.argv[3] if len(sys.argv) > 3 else 'ldg'   # ldg | tma<KB>
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void __launch_bounds__(512, 1) kstream(const uint4* __restrict__ w, long long nchunk, long long* __restrict__ tl, unsigned* __restrict__ sink) {
  extern __shared__ uint4 sm[];
  long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  const int G = gridDim.x, b = blockIdx.x, t = threadIdx.x;
  uint4 a = make_uint4(0, 0, 0, 0);
  // chunk = 8 KB = 512 x 16 B: one LDG.128 per thread per chunk, 4 chunks in flight per thread
  for (long long c = b; c < nchunk; c += 4LL * G) {
    uint4 v[4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const long long cc = c + (long long)u * G;
      v[u] = cc < nchunk ? __ldcs(w + cc * 512 + t) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < 4; u++) { a.x ^= v[u].x; a.y ^= v[u].y; a.z ^= v[u].z; a.w ^= v[u].w; }
  }
  sm[t] = a;
  __syncthreads();
  long long t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  if (t == 0) { tl[b * 4] = t0; tl[b * 4 + 1] = t1; tl[b * 4 + 2] = smid; }
  if ((a.x ^ a.y ^ a.z ^ a.w) == 0x12345678u) sink[0] = 1;
}
__device__ __forceinline__ void mbar_init(unsigned bar, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(c)); }
__device__ __forceinline__ void mbar_wait(unsigned bar, unsigned ph) { asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(ph) : "memory"); }
__global__ void __launch_bounds__(512, 1) ktma(const unsigned char* __restrict__ w, long long nchunk, long long* __restrict__ tl, unsigned* __restrict__ sink, int CB) {
  extern __shared__ __align__(128) unsigned char smb[];
  __shared__ __align__(8) unsigned long long full[2], empty[2];
  long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  const int G = gridDim.x, b = blockIdx.x, t = threadIdx.x;
  const unsigned sb = (unsigned)__cvta_generic_to_shared(smb);
  const unsigned fb = (unsigned)__cvta_generic_to_shared(full), eb = (unsigned)__cvta_generic_to_shared(empty);
  if (t == 0) { for (int i = 0; i < 2; i++) { mbar_init(fb + 8 * i, 1); mbar_init(eb + 8 * i, 512); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  // CTA b streams chunks b, b + G, ... (CB bytes each: step-major), 2 slots
  long long nmine = (nchunk - b + G - 1) / G;
  auto issue = [&](long long j) {
    const int s = (int)(j & 1);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb + 8 * s), "r"(CB) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(sb + s * CB), "l"(w + (b + j * G) * (long long)CB), "r"(CB), "r"(fb + 8 * s) : "memory");
  };
  if (t == 0) { for (long long j = 0; j < 2 && j < nmine; j++) issue(j); }
  uint4 a = make_uint4(0, 0, 0, 0);
  for (long long j = 0; j < nmine; j++) {
    const int s = (int)(j & 1);
    mbar_wait(fb + 8 * s, (unsigned)((j >> 1) & 1));
    const uint4* q = (const uint4*)(smb + s * CB);
    for (int i = t; i < CB / 16; i += 512) { uint4 v = q[i]; a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w; }
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(eb + 8 * s) : "memory");
    if (t == 0 && j + 2 < nmine) { mbar_wait(eb + 8 * s, (unsigned)((j >> 1) & 1)); issue(j + 2); }
  }
  __syncthreads();
  long long t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  if (t == 0) { tl[b * 4] = t0; tl[b * 4 + 1] = t1; tl[b * 4 + 2] = smid; }
  if ((a.x ^ a.y ^ a.z ^ a.w) == 0x12345678u) sink[0] = 1;
}
void run_tma(torch::Tensor w, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t CB) {
  const long long nchunk = w.numel() / CB;
  cudaFuncSetAttribute(ktma, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * (int)CB);
  ktma<<<(int)G, 512, 2 * (int)CB, at::cuda::getCurrentCUDAStream()>>>((const unsigned char*)w.data_ptr(), nchunk, (long long*)tl.data_ptr(), (unsigned*)sink.data_ptr(), (int)CB);
}
void run(torch::Tensor w, torch::Tensor tl, torch::Tensor sink, int64_t G) {
  const long long nchunk = w.numel() / 8192;
  cudaFuncSetAttribute(kstream, cudaFuncAttributeMaxDynamicSharedMemorySize, 150 * 1024);
  kstream<<<(int)G, 512, 150 * 1024, at::cuda::getCurrentCUDAStream()>>>((const uint4*)w.data_ptr(), nchunk, (long long*)tl.data_ptr(), (unsigned*)sink.data_ptr());
}
'''
ext = load_inline('smspeed2', cpp_sources='void run(torch::Tensor w, torch::Tensor tl, torch::Tensor sink, int64_t G); void run_tma(torch::Tensor w, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t CB);',
                  cuda_sources=src, functions=['run', 'run_tma'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
dev = 'cuda'
G = torch.cuda.get_device_properties(0).multi_processor_count
nbytes = int(MB * (1 << 20)) // (48 * 1024) * (48 * 1024)
w = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device=dev)
fl = torch.ones(128 << 20, dtype=torch.float32, device=dev)   # 512 MB flush
tl = torch.zeros(G * 4, dtype=torch.int64, device=dev)
sink = torch.zeros(4, dtype=torch.int32, device=dev)
ends = []   # [R][G] end - run median end, indexed by smid
for r in range(R + 2):
    fl.add_(1.0); torch.cuda.synchronize()
    (ext.run(w, tl, sink, G) if MODE == 'ldg' else ext.run_tma(w, tl, sink, G, int(MODE[3:]) * 1024)); torch.cuda.synchronize()
    if r < 2:
        continue
    v = tl.view(G, 4).cpu()
    t0 = v[:, 0].min()
    e = (v[:, 1] - t0).double() / 1e3
    sm = v[:, 2].long()
    row = torch.full((G,), float('nan'), dtype=torch.float64)
    row[sm] = e - e.median()
    ends.append(row)
E = torch.stack(ends)   # [R][G by smid]
mean = E.nanmean(dim=0)
std = (E - mean).pow(2).nanmean(dim=0).sqrt()
order = torch.argsort(mean)
print(f"[{MODE}] stream {nbytes / 1e6:.1f} MB, {G} CTAs, {R} runs; per-run end spread (max - median) median {float((E.nan_to_num(-1e9).max(dim=1).values).median()):.2f} us")
print("fastest SMs (mean end - median, us):", " ".join(f"{int(i)}:{mean[i]:+.2f}" for i in order[:8]))
print("slowest SMs:", " ".join(f"{int(i)}:{mean[i]:+.2f}+-{std[i]:.2f}" for i in order[-12:]))
# consistency: split runs in halves, correlate per-SM means
h = R // 2
m1, m2 = E[:h].nanmean(dim=0), E[h:].nanmean(dim=0)
ok = ~(m1.isnan() | m2.isnan())
c = torch.corrcoef(torch.stack([m1[ok], m2[ok]]))[0, 1]
print(f"split-half correlation of per-SM mean end: {float(c):.3f}; per-SM mean range {float(mean.min()):+.2f} .. {float(mean.max()):+.2f} us; typical run-to-run std {float(std.median()):.2f} us")
