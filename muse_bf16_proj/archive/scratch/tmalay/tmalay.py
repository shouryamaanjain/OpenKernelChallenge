# Does the W layout matter for TMA bulk-copy streams? 132 CTAs, each a ring of NS slots x CH bytes (cp.async.bulk
# global -> smem, one producer thread, consumer = the same thread waiting on the mbarrier and re-issuing).
# Layouts: 0 = CTA-major (CTA c owns a contiguous span, chunk j at c*per + j*CH)
#          1 = step-major (chunk j of all CTAs contiguous: (j*G + c)*CH)
#          2 = pair-step (2 CTAs share a contiguous 2*CH span per step, i.e. step-major in units of 2 CTAs) - same as 1 here
import sys, statistics, fcntl, os, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" :: "r"(b), "r"(ph) : "memory"); }
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
extern __shared__ __align__(1024) uint8_t smem[];
__global__ void __launch_bounds__(128) tstream(const uint8_t* __restrict__ w, long long nbytes, int CH, int NS, int layout, uint32_t* out, long long* tl) {
  const int G = gridDim.x, c = blockIdx.x;
  uint64_t* bars = (uint64_t*)(smem + NS * CH);
  const long long per = nbytes / G;
  const int nch = (int)(per / CH);
  long long t0 = gt(), tf = 0;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NS; s++) mbar_init(sa(&bars[s]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    auto src = [&](int j) -> const uint8_t* {
      if (layout == 0) return w + (long long)c * per + (long long)j * CH;
      return w + ((long long)j * G + c) * CH;
    };
    int issued = 0;
    for (; issued < NS && issued < nch; issued++) { uint32_t b = sa(&bars[issued]); mbar_expect(b, CH); bulk(sa(smem + issued * CH), src(issued), CH, b); }
    uint32_t acc = 0;
    for (int j = 0; j < nch; j++) {
      int s = j % NS; uint32_t ph = (j / NS) & 1;
      mbar_wait(sa(&bars[s]), ph);
      if (j == 0) tf = gt();
      acc ^= *(volatile uint32_t*)(smem + s * CH);
      if (issued < nch) { uint32_t b = sa(&bars[s]); mbar_expect(b, CH); bulk(sa(smem + s * CH), src(issued), CH, b); issued++; }
    }
    if (acc == 0x12345678u) out[0] = acc;
    if (tl) { tl[c * 3] = t0; tl[c * 3 + 1] = tf; tl[c * 3 + 2] = gt(); }
  }
}
void run(torch::Tensor w, int64_t nbytes, int64_t CH, int64_t NS, int64_t layout, torch::Tensor out, torch::Tensor tl) {
  auto st = c10::cuda::getCurrentCUDAStream();
  int sm = NS * CH + NS * 8;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(tstream, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024); init = true; }
  long long* tp = tl.numel() ? (long long*)tl.data_ptr() : nullptr;
  tstream<<<132, 128, sm, st>>>((const uint8_t*)w.data_ptr(), nbytes, (int)CH, (int)NS, (int)layout, (uint32_t*)out.data_ptr(), tp);
}
"""
CPP = "void run(torch::Tensor w, int64_t nbytes, int64_t CH, int64_t NS, int64_t layout, torch::Tensor out, torch::Tensor tl);"
ext = load_inline("tmalay1", cpp_sources=CPP, cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
out = torch.zeros(4, dtype=torch.int32, device="cuda")
empty = torch.zeros(0, dtype=torch.int64, device="cuda")
tl = torch.zeros(132 * 3, dtype=torch.int64, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
x0 = torch.zeros(1, device="cuda")
gfix = graph(lambda: x0.add_(1))
lk = open('/work/.gpu.lock', 'w')
for MB in (28, 50):
    for CH, NS in ((24576, 4), (16384, 8), (8192, 12), (32768, 6)):
        nb = MB << 20
        nb -= nb % (132 * CH)
        w = torch.randint(0, 255, (nb,), dtype=torch.uint8, device="cuda")
        gs = {L: graph(lambda L=L: ext.run(w, nb, CH, NS, L, out, empty)) for L in (0, 1)}
        fcntl.flock(lk, fcntl.LOCK_EX)
        ev = {k: [] for k in ("L0", "L1", "fixed")}
        for r in range(31):
            for name in (("L0", "L1", "fixed") if r % 2 == 0 else ("fixed", "L1", "L0")):
                FL.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); (gfix if name == "fixed" else gs[int(name[1])]).replay(); b.record()
                ev[name].append((a, b))
        torch.cuda.synchronize()
        med = {k: statistics.median(a.elapsed_time(b) * 1e3 for a, b in v) for k, v in ev.items()}
        firsts = {}
        for L in (0, 1):
            FL.sum(); tl.zero_(); ext.run(w, nb, CH, NS, L, out, tl); torch.cuda.synchronize()
            t = tl.view(132, 3).cpu().double(); t0 = t[:, 0].min()
            firsts[L] = ((t[:, 1] - t0).median().item() / 1e3, (t[:, 2] - t0).median().item() / 1e3)
        fcntl.flock(lk, fcntl.LOCK_UN)
        gbs = lambda us: nb / (us * 1e-6) / 1e12
        print(f"{MB} MB CH {CH // 1024}K NS {NS}: CTA-major {med['L0'] - med['fixed']:.2f} us ({gbs(med['L0'] - med['fixed']):.2f} TB/s)"
              f"  step-major {med['L1'] - med['fixed']:.2f} us ({gbs(med['L1'] - med['fixed']):.2f})"
              f" | first chunk {firsts[0][0]:.2f} / {firsts[1][0]:.2f}  end med {firsts[0][1]:.2f} / {firsts[1][1]:.2f}", flush=True)
        del w
