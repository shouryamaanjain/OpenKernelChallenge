# Replica of lean1s's prologue chain (d1s): P = seq_lens[0] -> 2 page-table entries per thread (slot 16w + 8i + lane/4) ->
# [sincosf(P * fr)] -> K and V 16-byte loads of the KV head's 64-byte half rows (ld.global.nc.L2::128B) -> stamps.
# 32 CTAs (16 per KV head, kh = blockIdx.y), 256 threads, cold L2 (memset 128 MB between reps). Real-shaped inputs:
# page table = randperm over an 80001-row pool, K/V caches [80001][2][64] fp8 (10 MB each), P = 80000.
# MODE bit 0: include the sincosf between the entry loads and the K/V loads (as lean1s); bit 1: stamp per warp.
import os, torch
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint4 ldnc(const void* a) { uint4 v; asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a)); return v; }
template <int MODE>
__global__ void __launch_bounds__(256, 1) chain(const int* seq_lens, const int* page_table, const uint8_t* kc, const uint8_t* vc,
                                               const float* inv_freq, unsigned long long* st, unsigned* sink) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rank = blockIdx.x, kh = blockIdx.y;
  const unsigned long long t0 = gt();
  const int P = __ldg(seq_lens);
  const float fr = __ldg(inv_freq + lane);
  const int kbase = P - 2048 + 128 * rank, gk0 = 16 * warp + (lane >> 2), gc = lane & 3;
  int ent[2];
  #pragma unroll
  for (int i = 0; i < 2; i++) { const int pos = kbase + gk0 + 8 * i; ent[i] = pos >= 0 ? __ldg(page_table + pos) : -1; }
  unsigned long long t1 = 0;
  if (MODE & 2) { asm volatile("" :: "r"(P)); t1 = gt(); }
  float sn = 0.f, cn = 1.f;
  if (MODE & 1) sincosf((float)P * fr, &sn, &cn);
  uint4 kr[2], vr[2];
  #pragma unroll
  for (int i = 0; i < 2; i++) {
    if (ent[i] >= 0) { kr[i] = ldnc(kc + ((size_t)ent[i] * 2 + kh) * 64 + 16 * gc); vr[i] = ldnc(vc + ((size_t)ent[i] * 2 + kh) * 64 + 16 * gc); }
    else { kr[i] = make_uint4(0, 0, 0, 0); vr[i] = make_uint4(0, 0, 0, 0); }
  }
  const unsigned long long t2 = gt();   // issue done (entries landed by then: the K/V addresses needed them)
  unsigned acc = kr[0].x ^ kr[1].y ^ vr[0].z ^ vr[1].w ^ __float_as_uint(sn + cn);
  acc = __shfl_xor_sync(0xffffffffu, acc, 1);
  const unsigned long long t3 = gt();   // this warp's K/V landed
  if (lane == 0) { unsigned long long* s = st + ((kh * 16 + rank) * 8 + warp) * 4; s[0] = t0; s[1] = t1; s[2] = t2; s[3] = t3; }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}
void run(torch::Tensor sl, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, torch::Tensor fr, torch::Tensor st, torch::Tensor sink, int64_t mode) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  dim3 g(16, 2);
  #define A (const int*)sl.data_ptr(), (const int*)pt.data_ptr(), (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(), (const float*)fr.data_ptr(), (unsigned long long*)st.data_ptr(), (unsigned*)sink.data_ptr()
  if (mode == 0) chain<0><<<g, 256, 0, s>>>(A); else if (mode == 1) chain<1><<<g, 256, 0, s>>>(A);
  else if (mode == 2) chain<2><<<g, 256, 0, s>>>(A); else chain<3><<<g, 256, 0, s>>>(A);
}
"""
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("attn_l1chain_probe_v1", cpp_sources="void run(torch::Tensor sl, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, torch::Tensor fr, torch::Tensor st, torch::Tensor sink, int64_t mode);",
                cuda_sources=CUDA, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
N = 80001
sl = torch.tensor([80000], dtype=torch.int32, device=dev)
pt = torch.randperm(N, device=dev).to(torch.int32)
kc = torch.randint(0, 255, (N * 128,), dtype=torch.uint8, device=dev)
vc = torch.randint(0, 255, (N * 128,), dtype=torch.uint8, device=dev)
fr = (1.0 / (500000.0 ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
st = torch.zeros(32 * 8 * 4, dtype=torch.int64, device=dev); sink = torch.zeros(4, dtype=torch.int32, device=dev)
flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
for mode in (0, 2):
    rows = []
    for rep in range(25):
        flush.fill_(rep); torch.cuda.synchronize()
        m.run(sl, pt, kc, vc, fr, st, sink, mode); torch.cuda.synchronize()
        s = st.view(32 * 8, 4).cpu().double()
        t0 = s[:, 0].min()
        own = (s[:, 3] - s[:, 0]) / 1000.0          # per warp: its own start -> its K/V landed
        start = (s[:, 0] - t0) / 1000.0             # launch skew of this warp's start
        pl = ((s[:, 1] - s[:, 0]) / 1000.0) if mode & 2 else own * 0
        rows.append((float(own.median()), float(own.max()), float(start.median()), float(start.max()), float(pl.median())))
    rows.sort()
    r = rows[len(rows) // 2]
    print(f"mode {mode}: per-warp own start -> K/V landed p50 {r[0]:.2f} max {r[1]:.2f} | start skew p50 {r[2]:.2f} max {r[3]:.2f}" + (f" | own start -> P landed p50 {r[4]:.2f}" if mode & 2 else ""))
