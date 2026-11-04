# L1 reload latency under an in-flight TMA (cp.async.bulk) weight stream, for the MoE session's question.
# One CTA per SM (132), 512 threads (16 warps), dynamic smem SMEM. Warp 0 lane 0 = producer: a ring of NS x 16 KB 1-D bulk
# copies global -> smem (mbarrier complete_tx), refilled as they land, NITER copies in total. Warp 1 lanes 0-7 = prober (one
# 128 B line, 16 B per lane): waits until the stream is in flight, then for 12 distinct rows: first load (miss), use, reload
# the SAME address, use; clock64 around each. Warp 2 does the same with cp.async.ca warming (+ wait_all) then ld.global.ca.
# Modes: SMEM 64 KB vs 200 KB; stream on/off; load flavour .ca / .nc (ld.global.nc) / .cg.
import os, sys, torch
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long c64() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ unsigned long long c64d(unsigned x) { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) : "r"(x) : "memory"); return t; }
template <int FL>   // 0: ld.global.ca, 1: ld.global.nc, 2: ld.global.cg
__device__ __forceinline__ uint4 ldx(const void* a) {
  uint4 v;
  if (FL == 0) asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory");
  else if (FL == 1) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory");
  else asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ unsigned lda(const void* a) { unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v; }
__device__ __forceinline__ void probe4(unsigned long long* cnt, const uint8_t* hb, unsigned long long* o) {
  unsigned long long t0 = c64();
  const unsigned long long v = atomicAdd(cnt, 1ull);
  unsigned off = (unsigned)(v >> 40);
  unsigned long long t1 = c64d(off);
  off += ldx<2>(hb + off).x;
  unsigned long long t2 = c64d(off);
  off += ldx<2>(hb + 4096 + off).x;
  unsigned long long t3 = c64d(off);
  off += lda(hb + 8192 + off);
  unsigned long long t4 = c64d(off);
  o[0] = t1 - t0; o[1] = t2 - t1; o[2] = t3 - t2; o[3] = t4 - t3 + (off == 0x7fffffffu);
}
template <int FL>
__global__ void __launch_bounds__(512, 1) k(const uint8_t* wsrc, const uint8_t* probe, unsigned long long* out, int stream, int niter, int ns, int nslots, int plane) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ __align__(8) unsigned long long bar[16];
  __shared__ int started;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const unsigned CH = 16384;
  if (tid == 0) { started = 0; for (int i = 0; i < 16; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared(&bar[i]))); }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  if (warp == 0 && lane == 0) {   // the TMA-issuing thread's own atomicAdd / ld.cg chain: warm the lines first (L2 hits later)
    unsigned long long* cnt = out + ((size_t)blockIdx.x * 2 + 0) * 32 + 31;
    const uint8_t* hb = probe + ((size_t)blockIdx.x * 64 + 50) * 4096 + 3072;
    unsigned w0 = 0;
    for (int j = 0; j < 4; j++) w0 += ldx<2>(hb + j * 4096).x;
    atomicAdd(cnt, 1ull);
    if (w0 == 0x7fffffffu) out[5] = w0;
    if (!stream) {
      for (int q = 0; q < 3; q++) {
        probe4(cnt, hb, out + ((size_t)blockIdx.x * 2 + 0) * 32 + 12 + q * 4);
      }
    }
  }
  if (warp == 0 && stream) {
    const uint8_t* src = wsrc + (size_t)blockIdx.x * niter * CH;
    unsigned long long* cnt = out + ((size_t)blockIdx.x * 2 + 0) * 32 + 31;
    const uint8_t* hb = probe + ((size_t)blockIdx.x * 64 + 50) * 4096 + 3072;
    for (int i = 0; i < niter; i++) {
      const int s = i % ns;
      const unsigned b = (unsigned)__cvta_generic_to_shared(&bar[s]);
      if (i >= ns) {   // wait for this slot's previous copy
        const unsigned par = ((i / ns) - 1) & 1;
        asm volatile("{ .reg .pred P; W: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W; }" :: "r"(b), "r"(par) : "memory");
      }
      if (lane == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(CH) : "memory");
        const unsigned dst = (unsigned)__cvta_generic_to_shared(sm + (size_t)s * CH);
        unsigned long long pol;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     :: "r"(dst), "l"(src + (size_t)i * CH), "r"(CH), "r"(b), "l"(pol) : "memory");
        if (i == ns) atomicExch(&started, 1);
      }
      __syncwarp();
      if (lane == plane && (i == ns || i == ns + 8 || i == ns + 16)) {   // own copies in flight: time an atomicAdd (result used) then a dependent ld.cg chain (L2 hits)
        const int q = (i - ns) / 8;
        probe4(cnt, hb, out + ((size_t)blockIdx.x * 2 + 0) * 32 + 12 + q * 4);
      }
    }
  }
  if (warp == 6 && lane == 0 && stream && plane == 0) {   // a different warp: same dependent atomicAdd + ld.cg probe, 3 times while warp 0 streams
    while (atomicAdd(&started, 0) == 0) { }
    unsigned long long* cnt = out + ((size_t)blockIdx.x * 2 + 1) * 32 + 23;
    const uint8_t* hb = probe + ((size_t)blockIdx.x * 64 + 54) * 4096 + 3072;
    for (int q = 0; q < 3; q++) {
      unsigned long long ts = c64();
      while (c64() - ts < 4000) { }
      probe4(cnt, hb, out + (size_t)132 * 64 + (size_t)blockIdx.x * 32 + q * 4);
    }
    
  }
  if (warp == 1 && lane < 8) {   // dependent chains: same line x64 (1 miss + 63 potential L1 hits) and 64 distinct lines
    if (stream) { while (atomicAdd(&started, 0) == 0) { } }
    for (int r = 0; r < 6; r++) {
      const uint8_t* a = probe + ((size_t)blockIdx.x * 64 + r * 2) * 4096 + lane * 16;
      unsigned off = 0;
      unsigned long long t0 = c64();
      #pragma unroll 1
      for (int j = 0; j < 64; j++) { uint4 v = ldx<FL>(a + off); off += v.x; }
      unsigned long long t1 = c64();
      const uint8_t* b = probe + ((size_t)blockIdx.x * 64 + 12 + r) * 4096 + lane * 16;
      unsigned long long t2 = c64();
      #pragma unroll 1
      for (int j = 0; j < 32; j++) { uint4 v = ldx<FL>(b + (size_t)j * 131072 + off); off += v.x; }   // distinct lines (probe rows of other CTAs)
      unsigned long long t3 = c64();
      if (lane == 0) { out[((size_t)blockIdx.x * 2 + 0) * 32 + 2 * r] = (t1 - t0) / 64; out[((size_t)blockIdx.x * 2 + 0) * 32 + 2 * r + 1] = (t3 - t2) / 32; }
      if (off == 0x7fffffffu) out[0] = off;
    }
  }
  if (warp == 2 && lane < 8) {   // cp.async.ca warm of a line, then a 64-long dependent ld.global.ca chain on it
    if (stream) { while (atomicAdd(&started, 0) == 0) { } }
    uint8_t* wbuf = sm + (size_t)(nslots - 1) * CH + lane * 16;
    for (int r = 0; r < 6; r++) {
      const uint8_t* a = probe + ((size_t)blockIdx.x * 64 + 40 + r * 2) * 4096 + lane * 16;
      unsigned long long t0 = c64();
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(wbuf)), "l"(a) : "memory");
      asm volatile("cp.async.wait_all;" ::: "memory");
      unsigned long long t1 = c64();
      unsigned off = 0;
      #pragma unroll 1
      for (int j = 0; j < 64; j++) { uint4 v = ldx<0>(a + off); off += v.x; }
      unsigned long long t2 = c64();
      if (lane == 0) { out[((size_t)blockIdx.x * 2 + 1) * 32 + 2 * r] = t1 - t0; out[((size_t)blockIdx.x * 2 + 1) * 32 + 2 * r + 1] = (t2 - t1) / 64; }
      if (off == 0x7fffffffu) out[1] = off;
    }
  }
  if (warp == 3 && lane == 0) {   // a small 128 B TMA bulk copy (own mbarrier) behind the stream
    if (stream) { while (atomicAdd(&started, 0) == 0) { } }
    __shared__ __align__(8) unsigned long long sbar;
    const unsigned b = (unsigned)__cvta_generic_to_shared(&sbar);
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(b));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint8_t* dst = sm + (size_t)(nslots - 1) * CH + 4096;
    for (int r = 0; r < 6; r++) {
      const uint8_t* a = probe + ((size_t)blockIdx.x * 64 + 52 + r) * 4096;
      unsigned long long t0 = c64();
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(128u) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(a), "r"(128u), "r"(b) : "memory");
      const unsigned par = r & 1;
      asm volatile("{ .reg .pred P; W3: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W3; }" :: "r"(b), "r"(par) : "memory");
      unsigned long long t1 = c64();
      out[((size_t)blockIdx.x * 2 + 1) * 32 + 16 + r] = t1 - t0;
    }
  }
  if (warp == 4 && lane < 8) {   // a warp with a cp.async pending behind the stream, then a plain ld.global of ANOTHER line
    if (stream) { while (atomicAdd(&started, 0) == 0) { } }
    uint8_t* wb = sm + (size_t)(nslots - 1) * CH + 8192 + lane * 16;
    for (int r = 0; r < 6; r++) {
      const uint8_t* a = probe + ((size_t)blockIdx.x * 64 + 58 + (r % 3)) * 4096 + lane * 16;
      const uint8_t* bb = probe + ((size_t)((blockIdx.x + 7) % 132) * 64 + 61 + (r % 3)) * 4096 + 2048 + lane * 16;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(wb)), "l"(a) : "memory");
      asm volatile("cp.async.commit_group;" ::: "memory");
      unsigned long long t0 = c64();
      unsigned off = 0;
      #pragma unroll 1
      for (int j = 0; j < 4; j++) { uint4 v = ldx<2>(bb + (size_t)j * 131072 + off); off += v.x; }   // 4 dependent ld.cg misses
      unsigned long long t1 = c64();
      asm volatile("cp.async.wait_all;" ::: "memory");
      unsigned long long t2 = c64();
      if (lane == 0) { out[((size_t)blockIdx.x * 2 + 1) * 32 + 24 + r] = (t1 - t0) / 4; }
      if (off == 0x7fffffffu) out[2] = off;
      (void)t2;
    }
  }
  if (warp == 5 && lane < 8) {   // lane 0 issues a 16 KB cp.async.bulk.prefetch.L2 (cold region), then the warp's dependent ld.cg chain
    if (stream) { while (atomicAdd(&started, 0) == 0) { } }
    for (int r = 0; r < 6; r++) {
      const uint8_t* pf = wsrc + (size_t)((blockIdx.x * 7 + r * 977) % (132 * 90)) * 16384 + 3 * 4096;   // a weight-source region (cold)
      if (lane == 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(pf), "r"(16384u) : "memory");
      const uint8_t* bb = probe + ((size_t)((blockIdx.x + 11) % 132) * 64 + 62) * 4096 + 1024 + lane * 16;
      unsigned off = 0;
      unsigned long long t0 = c64();
      #pragma unroll 1
      for (int j = 0; j < 4; j++) { uint4 v = ldx<2>(bb + (size_t)j * 131072 + off); off += v.x; }
      unsigned long long t1 = c64();
      if (lane == 0) out[((size_t)blockIdx.x * 2 + 1) * 32 + 30 + (r & 1)] += (t1 - t0) / 4;
      if (off == 0x7fffffffu) out[3] = off;
    }
  }
  __syncthreads();
  if (warp == 0 && lane == 0 && stream) {   // drain: wait for every outstanding copy before exit
    for (int s = 0; s < ns && s < niter; s++) {
      const int last = ((niter - 1 - s) / ns) * ns + s;
      const unsigned par = (last / ns) & 1;
      const unsigned b = (unsigned)__cvta_generic_to_shared(&bar[s]);
      asm volatile("{ .reg .pred P; W2: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W2; }" :: "r"(b), "r"(par) : "memory");
    }
  }
}
void run(torch::Tensor w, torch::Tensor p, torch::Tensor out, int64_t smem, int64_t stream, int64_t fl, int64_t niter, int64_t ns, int64_t plane) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  auto f = fl == 0 ? k<0> : (fl == 1 ? k<1> : k<2>);
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  f<<<132, 512, (size_t)smem, s>>>((const uint8_t*)w.data_ptr(), (const uint8_t*)p.data_ptr(), (unsigned long long*)out.data_ptr(), (int)stream, (int)niter, (int)ns, (int)(smem / 16384), (int)plane);
}
"""
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("attn_l1tma_probe_v10", cpp_sources="void run(torch::Tensor w, torch::Tensor p, torch::Tensor out, int64_t smem, int64_t stream, int64_t fl, int64_t niter, int64_t ns, int64_t plane);",
                cuda_sources=CUDA, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
NITER = 96
w = torch.randint(0, 255, (132 * NITER * 16384,), dtype=torch.uint8, device=dev)   # ~208 MB weight stream source
p = torch.zeros(132 * 64 * 4096 + 32 * 131072 + 4096, dtype=torch.uint8, device=dev)   # zeros: the chains' offsets stay 0
out = torch.zeros(132 * 2 * 32 + 132 * 32, dtype=torch.int64, device=dev)
flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
import statistics
print("cycles per load (medians over 132 CTAs x 6 rows x 5 reps); dependent chains, so each load completes before the next issues")
PLANE = int(os.environ.get('PLANE', '0'))
NSL = [int(x) for x in os.environ.get('NSLIST', '').split(',') if x]
cases = [(200 * 1024, n, 1) for n in NSL] if NSL else [(sm_, min(12, sm_ // 16384 - 1), st_) for sm_ in (64 * 1024, 200 * 1024) for st_ in (0, 1)]
for smem, ns, stream in cases:
    if True:
        for fl in (0,):
            fr, rl, wf, wr, tm, pl, pp, oa, oc, oc2, oc3, xa, xl, xl2, xq = [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
            for rep in range(5):
                flush.fill_(rep); torch.cuda.synchronize()
                out.zero_()
                m.run(w, p, out, smem, stream, fl, NITER, ns, PLANE); torch.cuda.synchronize()
                o = out[:132 * 64].view(132, 2, 16, 2).cpu()
                fr += o[:, 0, :6, 0].flatten().tolist(); rl += o[:, 0, :6, 1].flatten().tolist()
                wf += o[:, 1, :6, 0].flatten().tolist(); wr += o[:, 1, :6, 1].flatten().tolist(); tm += out[:132 * 64].view(132, 2, 32).cpu()[:, 1, 16:22].flatten().tolist(); pl += out[:132 * 64].view(132, 2, 32).cpu()[:, 1, 24:30].flatten().tolist(); pp += (out[:132 * 64].view(132, 2, 32).cpu()[:, 1, 30:32].sum(1) / 6).flatten().tolist(); ov = out[:132 * 64].view(132, 2, 32).cpu()[:, 0, 12:24].reshape(132, 3, 4); oa += ov[:, :, 0].flatten().tolist(); oc += ov[:, :, 1].flatten().tolist(); oc2 += ov[:, :, 2].flatten().tolist(); oc3 += ov[:, :, 3].flatten().tolist(); xv = out[132 * 64:].view(132, 32).cpu()[:, :12].reshape(132, 3, 4); xa += xv[:, :, 0].flatten().tolist(); xl += xv[:, :, 1].flatten().tolist(); xl2 += xv[:, :, 2].flatten().tolist(); xq += xv[:, :, 3].flatten().tolist()
            md = lambda v: statistics.median([x for x in v if x > 0]) if any(x > 0 for x in v) else float("nan")
            fln = ["ca", "nc", "cg"][fl]
            print(f"smem {smem // 1024:3d} KB ns {ns:2d} stream {stream} ld.{fln}: same-line chain {md(fr):6.0f} cyc/load | distinct-line chain {md(rl):6.0f} cyc/load | cp.async.ca warm {md(wf):6.0f} then ld.ca chain {md(wr):5.0f} cyc/load | 128 B TMA {md(tm):6.0f} | ld.cg miss with own cp.async pending {md(pl):6.0f} | after own L2 bulk prefetch {md(pp):6.0f} cyc/load | TMA-issuing warp: atomicAdd {md(oa):6.0f}, then ld.cg #1 {md(oc):6.0f}, #2 {md(oc2):6.0f}, #3-4 {md(oc3):6.0f} cyc | other warp: atomicAdd {md(xa):6.0f}, ld.cg {md(xl):6.0f}, ld.cg {md(xl2):6.0f}, ld.acquire {md(xq):6.0f}", flush=True)
