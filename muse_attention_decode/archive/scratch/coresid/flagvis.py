# Cross-SM flag latency beside a TMA bulk stream (for the MoE session: W13 -> W2 hand-offs / claim counters).
# 132 CTAs (1 per SM), 512 threads. Warp 0 lane 0 keeps NS x 16 KB cp.async.bulk copies (evict_first) in flight from DRAM
# (stream=1) or nothing (stream=0). Pairs of CTAs (2k, 2k+1) ping-pong a flag through global memory, 8 rounds:
#   pinger: t0 = clock64; WRITE flag = r; spin until ack == r (ld.acquire.gpu); t1 = clock64  -> RTT = t1 - t0
#   ponger: spin until flag == r (ld.acquire.gpu); WRITE ack = r
# WRITE flavours (mode): 0 st.release.gpu | 1 red.release.gpu.add | 2 st.relaxed.gpu (no fence) | 3 atomicAdd (relaxed, result unused)
# Who signals (who): 0 = warp 6 (no async copies of its own) | 1 = warp 0 lane 0, the TMA-issuing thread (between its copies).
import os, torch, statistics
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long c64() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ unsigned lda(const unsigned* a) { unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v; }
__device__ __forceinline__ void wr(unsigned* a, unsigned v, unsigned prev, int mode) {
  if (mode == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(a), "r"(v) : "memory");
  else if (mode == 1) asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(a), "r"(v - prev) : "memory");
  else if (mode == 2) asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(a), "r"(v) : "memory");
  else atomicAdd(a, v - prev);
}
__device__ void pingpong(unsigned* flags, unsigned long long* out, int mode, int rounds) {
  const int pair = blockIdx.x >> 1, odd = blockIdx.x & 1;
  unsigned* f = flags + (size_t)pair * 64;        // flag line
  unsigned* a = flags + (size_t)pair * 64 + 32;   // ack line (another 128 B line)
  for (int r = 1; r <= rounds; r++) {
    if (!odd) {
      const unsigned long long t0 = c64();
      wr(f, (unsigned)r, (unsigned)(r - 1), mode);
      while (lda(a) != (unsigned)r) { }
      const unsigned long long t1 = c64();
      out[(size_t)blockIdx.x * 16 + r - 1] = t1 - t0;
    } else {
      while (lda(f) != (unsigned)r) { }
      wr(a, (unsigned)r, (unsigned)(r - 1), mode);
    }
  }
}
__global__ void __launch_bounds__(512, 1) k(const uint8_t* wsrc, unsigned* flags, unsigned long long* out, int stream, int niter, int ns, int mode, int who, int kind) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ __align__(8) unsigned long long bar[16];
  __shared__ int started;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const unsigned CH = 16384;
  if (tid == 0) { started = 0; for (int i = 0; i < 16; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared(&bar[i]))); }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  if (warp == 0 && lane == 0) {
    if (stream && kind == 0) {
      const uint8_t* src = wsrc + (size_t)blockIdx.x * niter * CH;
      unsigned long long pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int i = 0; i < niter; i++) {
        const int s = i % ns;
        const unsigned b = (unsigned)__cvta_generic_to_shared(&bar[s]);
        if (i >= ns) {
          const unsigned par = ((i / ns) - 1) & 1;
          asm volatile("{ .reg .pred P; W: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W; }" :: "r"(b), "r"(par) : "memory");
        }
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(CH) : "memory");
        const unsigned dst = (unsigned)__cvta_generic_to_shared(sm + (size_t)s * CH);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     :: "r"(dst), "l"(src + (size_t)i * CH), "r"(CH), "r"(b), "l"(pol) : "memory");
        if (i == ns) atomicExch(&started, 1);
        if (who == 1 && !(blockIdx.x & 1) && i >= ns && i < ns + 8 && i + ns < niter) {   // pinger = TMA thread; one round per refill
          const int pair = blockIdx.x >> 1, r = i - ns + 1;
          unsigned* f = flags + (size_t)pair * 64;
          unsigned* a = flags + (size_t)pair * 64 + 32;
          const unsigned long long t0 = c64();
          wr(f, (unsigned)r, (unsigned)(r - 1), mode);
          while (lda(a) != (unsigned)r) { }
          const unsigned long long t1 = c64();
          out[(size_t)blockIdx.x * 16 + r - 1] = t1 - t0;
        }
      }
      for (int s = 0; s < ns && s < niter; s++) {   // drain
        const int last = ((niter - 1 - s) / ns) * ns + s;
        const unsigned par = (last / ns) & 1;
        const unsigned b = (unsigned)__cvta_generic_to_shared(&bar[s]);
        asm volatile("{ .reg .pred P; W2: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W2; }" :: "r"(b), "r"(par) : "memory");
      }
    } else if (who == 1 && !(blockIdx.x & 1) && kind == 0) {
      pingpong(flags, out, mode, 8);
    }
  }
  if (kind == 1 && stream && warp >= 1 && warp <= 4) {   // LDGSTS gather stream: per warp a ring of ns stages x 4 KB (8 x 16 B per lane)
    const int wq = warp - 1;
    uint8_t* ring = sm + (size_t)wq * ns * 4096;
    unsigned x = blockIdx.x * 7919u + wq * 104729u + 12345u;
    if (wq == 0 && lane == 0) atomicExch(&started, 1);
    for (int i = 0; i < niter * 4; i++) {
      const int st = i % ns;
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        x = x * 1664525u + 1013904223u;
        const size_t line = (size_t)(x % (unsigned)(132u * (unsigned)niter * 128u));   // a random 128 B line of the source
        const uint8_t* g = wsrc + line * 128 + (lane & 7) * 16;
        const unsigned d = (unsigned)__cvta_generic_to_shared(ring + st * 4096 + j * 512 + lane * 16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(g) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      if (ns == 3) asm volatile("cp.async.wait_group 2;" ::: "memory");
      else if (ns == 6) asm volatile("cp.async.wait_group 5;" ::: "memory");
      else asm volatile("cp.async.wait_group 10;" ::: "memory");
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
  }
  if (warp == 6 && lane == 0 && (who == 0 || (blockIdx.x & 1))) {
    if (stream) { while (atomicAdd(&started, 0) == 0) { } }
    pingpong(flags, out, mode, 8);
  }
  __syncthreads();
}
void run(torch::Tensor w, torch::Tensor flags, torch::Tensor out, int64_t smem, int64_t stream, int64_t niter, int64_t ns, int64_t mode, int64_t who, int64_t kind) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  k<<<132, 512, (size_t)smem, s>>>((const uint8_t*)w.data_ptr(), (unsigned*)flags.data_ptr(), (unsigned long long*)out.data_ptr(), (int)stream, (int)niter, (int)ns, (int)mode, (int)who, (int)kind);
}
"""
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("attn_flagvis_probe_v3", cpp_sources="void run(torch::Tensor w, torch::Tensor flags, torch::Tensor out, int64_t smem, int64_t stream, int64_t niter, int64_t ns, int64_t mode, int64_t who, int64_t kind);",
                cuda_sources=CUDA, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
NITER = 400
w = torch.randint(0, 255, (132 * NITER * 16384,), dtype=torch.uint8, device=dev)
flags = torch.zeros(132 * 64, dtype=torch.int32, device=dev)
out = torch.zeros(132 * 16, dtype=torch.int64, device=dev)
flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
SMEM = 200 * 1024
KIND = int(os.environ.get('KIND', '0'))
modes = ["st.release", "red.release", "st.relaxed", "atomicAdd"]
print("stream kind:", ["TMA bulk", "LDGSTS gathers (4 warps)"][KIND]); print("ping-pong round trip (clock64 cycles, median over 66 pairs x 8 rounds x 5 reps); 1 RTT = 2 one-way flag latencies")
for who in ((0,) if KIND else (0, 1)):
    for mode in ((0, 2) if KIND else range(4)):
        row = []
        for ns in (0, 3, 6, 11):
            v = []
            for rep in range(5):
                flush.fill_(rep); flags.zero_(); out.zero_(); torch.cuda.synchronize()
                m.run(w, flags, out, SMEM, 1 if ns else 0, NITER, max(ns, 1), mode, who, KIND); torch.cuda.synchronize()
                v.append(out.view(132, 16)[0::2, :8].cpu())
            vv = torch.cat(v, 0).double()
            per = [float(vv[:, r].median()) for r in range(8)]
            row.append(f"{'idle' if ns == 0 else str(ns * 16) + ' KB'}: {statistics.median(per):6.0f} (r1 {per[0]:6.0f} r2-8 {min(per[1:]):5.0f}-{max(per[1:]):5.0f})")
        print(f"{'warp 6 (no copies)' if who == 0 else 'TMA thread pings'} {modes[mode]:12s} | " + " | ".join(row), flush=True)
