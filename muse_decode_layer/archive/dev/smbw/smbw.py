"""Per-SM streaming bandwidth under full-GPU load: is DRAM unfairness systematic by SM (%smid)?
Each of G CTAs (1 per SM: big smem) streams MB_PER_CTA from its own region with 1-D bulk TMA through a 4-deep ring,
records %smid, start/end globaltimer. Repeated R times (cold L2 between runs). Prints per-SM mean rate and the
correlation of per-SM rates between run halves."""
import torch, sys, os
from torch.utils.cpp_extension import load_inline
SRC = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t su32(const void* p){ return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned long long gt(){ unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void __launch_bounds__(64, 1) smbw(const unsigned char* __restrict__ src, long per, int chunk, long long* out, const long long* __restrict__ wtab){
  extern __shared__ __align__(128) unsigned char sm[];
  constexpr int D = 4;
  uint64_t* bar = (uint64_t*)(sm + D * 32768);
  const int tid = threadIdx.x;
  if (tid == 0){ for (int i = 0; i < D; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(&bar[i]))); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  unsigned smid0; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid0));
  const unsigned char* base = wtab ? src + wtab[2 * smid0] : src + (long)blockIdx.x * per;
  const int n = wtab ? (int)(wtab[2 * smid0 + 1] / chunk) : (int)(per / chunk);
  unsigned long long t0 = 0, t1 = 0;
  if (tid == 0){
    t0 = gt();
    for (int i = 0; i < n + D; i++){
      if (i >= D){ const int j = i - D, s = j % D; const uint32_t ph = (j / D) & 1;
        asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" :: "r"(su32(&bar[s])), "r"(ph) : "memory"); }
      if (i < n){ const int s = i % D;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(&bar[s])), "r"(chunk) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(su32(sm + s * 32768)), "l"(base + (long)i * chunk), "r"(chunk), "r"(su32(&bar[s])) : "memory"); }
    }
    t1 = gt();
    out[blockIdx.x * 4 + 0] = smid; out[blockIdx.x * 4 + 1] = (long long)t0; out[blockIdx.x * 4 + 2] = (long long)t1;
  }
}
void run(torch::Tensor src, int64_t per, int64_t chunk, int64_t G, torch::Tensor out, torch::Tensor wtab){
  cudaFuncSetAttribute(smbw, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 32768 + 1024);
  smbw<<<(int)G, 64, 4 * 32768 + 1024>>>((const unsigned char*)src.data_ptr(), (long)per, (int)chunk, (long long*)out.data_ptr(), wtab.numel() ? (const long long*)wtab.data_ptr() : nullptr);
}
'''
m = load_inline("smbw_z", cpp_sources="void run(torch::Tensor src, int64_t per, int64_t chunk, int64_t G, torch::Tensor out, torch::Tensor wtab);",
                cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3"], verbose=False)
G = torch.cuda.get_device_properties(0).multi_processor_count
MB = float(os.environ.get("MBPC", "4"))
per = int(MB * (1 << 20)); chunk = 32768
src = torch.empty(G * per, dtype=torch.uint8, device="cuda").random_()
flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
out = torch.zeros(G * 4, dtype=torch.int64, device="cuda")
R = int(os.environ.get("REPS", "40"))
rates = {}; starts = {}; ends = {}
for r in range(R):
    flush.add_(1); torch.cuda.synchronize()
    m.run(src, per, chunk, G, out, torch.empty(0, dtype=torch.int64, device="cuda")); torch.cuda.synchronize()
    o = out.view(G, 4).cpu()
    tmin = int(o[:, 1].min())
    for b in range(G):
        sid = int(o[b, 0]); dt = (int(o[b, 2]) - int(o[b, 1])) / 1e3   # us
        rates.setdefault(sid, []).append(per / dt / 1e3)   # GB/s
        starts.setdefault(sid, []).append((int(o[b, 1]) - tmin) / 1e3)
        ends.setdefault(sid, []).append((int(o[b, 2]) - tmin) / 1e3)
import statistics as st
sids = sorted(rates)
mean = {s: st.mean(rates[s]) for s in sids}
h1 = {s: st.mean(rates[s][: R // 2]) for s in sids}; h2 = {s: st.mean(rates[s][R // 2:]) for s in sids}
def corr(a, b):
    xs = [a[s] for s in sids]; ys = [b[s] for s in sids]
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys)); den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return num / den
vals = [mean[s] for s in sids]
print(f"G={G} per-CTA {MB} MB, reps {R}: per-SM rate GB/s mean {st.mean(vals):.1f} min {min(vals):.1f} max {max(vals):.1f} "
      f"cv {st.pstdev(vals)/st.mean(vals)*100:.1f}% | half-split correlation {corr(h1, h2):.3f} | total {sum(vals)/1000:.2f} TB/s")
print("slowest SMs:", sorted(sids, key=lambda s: mean[s])[:12])
print("fastest SMs:", sorted(sids, key=lambda s: -mean[s])[:12])
# per-run spread of end times (tail) for reference

st0 = {s: st.mean(starts[s]) for s in sids}; en = {s: st.mean(ends[s]) for s in sids}
print(f"start skew mean {st.mean(st0.values()):.2f} max {max(st0.values()):.2f} us | corr(rate, start) {corr(mean, st0):.3f}")
print(f"end times: median {st.median(en.values()):.1f} max {max(en.values()):.1f} min {min(en.values()):.1f} us")
pairs = [(s, s ^ 1) for s in sids if s % 2 == 0 and (s ^ 1) in mean]
print(f"TPC-pair correlation (smid 2k vs 2k+1): {corr({p[0]: mean[p[0]] for p in pairs} if False else mean, mean):.3f}", end=" ")
xs = [mean[a] for a, b in pairs]; ys = [mean[b] for a, b in pairs]
mx, my = st.mean(xs), st.mean(ys)
c = sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / (sum((x-mx)**2 for x in xs) * sum((y-my)**2 for y in ys)) ** 0.5
print(f"-> pairs {c:.3f}")
print("rate by smid:", " ".join(f"{s}:{mean[s]:.1f}" for s in sids))

# blockIdx -> smid map stability (from the last run vs the first)
bmap = [int(x) for x in out.view(G, 4)[:, 0].cpu()]
# smid-keyed partition: bytes per SM proportional to its measured rate (table indexed by smid)
tot = G * per
NS = max(sids) + 1
w = [mean.get(s_, 0.0) for s_ in range(NS)]
sw = sum(w)
nb = [int(tot * wi / sw) // chunk * chunk if wi > 0 else 0 for wi in w]
offs = []; o_ = 0
for b in range(NS): offs.append(o_); o_ += nb[b]
assert o_ <= tot
wt = torch.tensor([x for b in range(NS) for x in (offs[b], nb[b])], dtype=torch.int64, device="cuda")
emp = torch.empty(0, dtype=torch.int64, device="cuda")
def span(wtab):
    res = []; maps_same = 0
    for r in range(20):
        flush.add_(1); torch.cuda.synchronize()
        m.run(src, per, chunk, G, out, wtab); torch.cuda.synchronize()
        o = out.view(G, 4).cpu()
        maps_same += int(len(set(int(x) for x in o[:, 0])) == G)   # one CTA per SM
        res.append((int(o[:, 2].max()) - int(o[:, 1].min())) / 1e3)
    return st.median(res), maps_same
u, mu = span(emp); wv, mw = span(wt)
print(f"pure stream {tot/2**20:.0f} MB: uniform span {u:.1f} us ({tot/u/1e6:.2f} TB/s) | smid-weighted span {wv:.1f} us ({o_/wv/1e6:.2f} TB/s) | distinct-SM launches {mu}/20 and {mw}/20")
