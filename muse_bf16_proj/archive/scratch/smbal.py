# Per-SM balanced streaming: pass 1 measures per-SM rates with equal chunks; pass 2 gives each SM (by %smid) a chunk
# proportional to its rate. Compare kernel end times (graph-replay timing, cold L2).
import os, sys, torch, statistics
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
template <int R>
__global__ void __launch_bounds__(512, 1) kern(const uint8_t* __restrict__ w, const int* __restrict__ tab, long long* tl, float* sink) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  long long t0 = gt();
  uint32_t smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  const int idx = tab[512] ? (int)smid : (int)blockIdx.x;      // tab[512] != 0: partition by SM id
  const int u0 = tab[idx], u1 = tab[idx + 1];                  // unit range [u0, u1)
  const uint8_t* base = w + (size_t)u0 * 1536;
  const int nu = u1 - u0;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * R * 1536;
  auto issue = [&](int n) {
    const uint8_t* p = base + (size_t)(warp + 16 * n) * 1536 + lane * 16;
    const uint32_t sb = ring + (n % R) * 1536;
    cp16(sb + lane * 16, p); cp16(sb + 512 + lane * 16, p + 512); cp16(sb + 1024 + lane * 16, p + 1024);
  };
  const int mine = (nu - warp + 15) / 16;
  for (int n = 0; n < R; n++) { if (n < mine) issue(n); cp_commit(); }
  float acc = 0.f;
  for (int n = 0; n < mine; n++) {
    cp_wait<R - 1>(); __syncwarp();
    const uint32_t sb = ring + (n % R) * 1536;
    uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(sb + lane * 4));
    uint32_t v2; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v2) : "r"(sb + 1024 + lane * 4));
    acc += __int_as_float((v ^ v2) & 0x3f800001u);
    __syncwarp();
    if (n + R < mine) issue(n + R);
    cp_commit();
  }
  cp_wait<0>();
  __syncthreads();
  long long te = gt();
  if (acc == 12345.f) sink[0] = acc;
  if (threadIdx.x == 0 && tl) { tl[blockIdx.x * 4 + 0] = smid; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 3] = te; }
}
void run(torch::Tensor w, torch::Tensor tab, torch::Tensor tl, torch::Tensor sink, int64_t G) {
  auto st = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(kern<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200000);
  kern<6><<<G, 512, 200000, st>>>((const uint8_t*)w.data_ptr(), (const int*)tab.data_ptr(), tl.numel() ? (long long*)tl.data_ptr() : nullptr, (float*)sink.data_ptr());
}
'''
ext = load_inline("smbal", cpp_sources="void run(torch::Tensor w, torch::Tensor tab, torch::Tensor tl, torch::Tensor sink, int64_t G);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
nsm = torch.cuda.get_device_properties(0).multi_processor_count
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
total_units = int(sys.argv[1]) if len(sys.argv) > 1 else 32768
w = torch.randint(0, 255, (total_units * 1536 + (1 << 20),), dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, device='cuda')
G = nsm
def mk_tab(shares, by_sm):
    cum = [0]
    tot = sum(shares)
    acc = 0.0
    for s in shares:
        acc += s; cum.append(int(round(acc / tot * total_units)))
    t = torch.zeros(513, dtype=torch.int32)
    t[:len(cum)] = torch.tensor(cum, dtype=torch.int32); t[512] = 1 if by_sm else 0
    return t.cuda()
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tgraphs(gs, reps=40):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
# pass 1: equal shares by SM id, measure per-SM stream time
tab_eq = mk_tab([1.0] * nsm, True)
tl = torch.zeros(G * 4, dtype=torch.int64, device='cuda')
per = {s: [] for s in range(nsm)}
for rep in range(15):
    FL.sum(); torch.cuda.synchronize(); ext.run(w, tab_eq, tl, sink, G); torch.cuda.synchronize()
    d = tl.view(G, 4).cpu(); t0 = d[:, 1].min()
    for i in range(G): per[int(d[i, 0])].append(float(d[i, 3] - d[i, 1]) / 1e3)
dur = [statistics.median(per[s]) for s in range(nsm)]
lat = 1.5
rate = [1.0 / max(d - lat, 0.5) for d in dur]
tabs = {"equal-by-block": mk_tab([1.0] * nsm, False), "equal-by-sm": tab_eq, "rate-by-sm": mk_tab(rate, True)}
# a softened version
tabs["half-rate-by-sm"] = mk_tab([0.5 + 0.5 * r / statistics.mean(rate) for r in rate], True)
empty_tl = torch.zeros(0, dtype=torch.int64, device='cuda')
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
names = list(tabs)
gs = [graph(lambda t=tabs[n]: ext.run(w, t, empty_tl, sink, G)) for n in names] + [gfix]
ts = tgraphs(gs)
print(f"total {total_units * 1536 / 1e6:.1f} MB, per-SM stream time with equal shares: min {min(dur):.2f} med {statistics.median(dur):.2f} max {max(dur):.2f}")
print(" | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])))
# verify the rate-balanced per-SM end times
for nm in ("rate-by-sm",):
    ends = []
    for rep in range(9):
        FL.sum(); torch.cuda.synchronize(); ext.run(w, tabs[nm], tl, sink, G); torch.cuda.synchronize()
        d = tl.view(G, 4).cpu(); t0 = d[:, 1].min(); e = ((d[:, 3] - t0).double() / 1e3).tolist(); ends.append(sorted(e))
    e = [statistics.median(x[i] for x in ends) for i in range(G)]
    print(f"  {nm}: CTA ends min {e[0]:.2f} p10 {e[G//10]:.2f} med {e[G//2]:.2f} p90 {e[9*G//10]:.2f} max {e[-1]:.2f}")
