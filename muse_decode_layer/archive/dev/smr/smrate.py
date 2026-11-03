"""Per-SM stream rate: 132-CTA TMA ring (S 8 x 13,312 B) streams 61.3 MB with an equal static split; each CTA records
(smid, globaltimer start, first-data, end). Cold L2 (read flush) per replay. Question: is per-SM throughput systematic
by SM id (so a static per-SM weighting could remove the slowest-SM tail)?  python3 dev/smr/smrate.py [reps] [mode]"""
import torch, statistics, fcntl, sys, json
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbi(uint32_t b, int c) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(b), "r"(c)); }
__device__ __forceinline__ void mbx(uint32_t b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mba(uint32_t b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbw(uint32_t b, uint32_t ph) { asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(b), "r"(ph) : "memory"); }
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory"); }
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ int smid() { int s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
// units per CTA: static split by blockIdx (mode 0) or by a per-SM cumulative table indexed by smid (mode 1)
template <int S> __global__ void __launch_bounds__(64, 1) tma_k(const unsigned char* w, int units, const int* cum, int mode, long long* rec) {
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* full = (uint64_t*)(sm + S * 13312); uint64_t* empty = full + S;
  const int id = mode ? smid() : blockIdx.x;
  const int u0 = mode ? cum[id] : (int)((long)units * blockIdx.x / gridDim.x);
  const int u1 = mode ? cum[id + 1] : (int)((long)units * (blockIdx.x + 1) / gridDim.x), nu = u1 - u0;
  const unsigned long long t0 = gt();
  if (threadIdx.x == 0) { for (int i = 0; i < S; i++) { mbi(su(&full[i]), 1); mbi(su(&empty[i]), 1); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 0; i < nu; i++) { const int s = i % S; if (i >= S) mbw(su(&empty[s]), ((i / S) - 1) & 1);
      mbx(su(&full[s]), 13312); bulk(su(sm + s * 13312), w + (size_t)(u0 + i) * 13312, 13312, su(&full[s])); }
  } else if (threadIdx.x == 32) {
    int acc = 0; unsigned long long t1 = 0;
    for (int i = 0; i < nu; i++) { const int s = i % S; mbw(su(&full[s]), (i / S) & 1); if (i == 0) t1 = gt(); acc += sm[s * 13312 + (i & 1023)]; mba(su(&empty[s])); }
    const unsigned long long t2 = gt();
    long long* r = rec + blockIdx.x * 5;
    r[0] = smid(); r[1] = (long long)t0; r[2] = (long long)t1; r[3] = (long long)t2; r[4] = nu + (acc == 0x7fffffff);
  }
}
void run(torch::Tensor w, torch::Tensor cum, int64_t mode, int64_t grid, torch::Tensor rec) {
  const int units = (int)(w.numel() / 13312);
  auto k = tma_k<8>; size_t smb = 8 * 13312 + 2 * 8 * 8 + 1024;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smb);
  k<<<(int)grid, 64, smb, at::cuda::getCurrentCUDAStream()>>>((const unsigned char*)w.data_ptr(), units, cum.data_ptr<int>(), (int)mode, reinterpret_cast<long long*>(rec.data_ptr<int64_t>()));
}
'''
m = load_inline("smrate_v2", cpp_sources="void run(torch::Tensor w, torch::Tensor cum, int64_t mode, int64_t grid, torch::Tensor rec);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
NU = 4608
w = torch.randint(0, 255, (NU * 13312,), dtype=torch.uint8, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
fsum = torch.zeros((), dtype=torch.float32, device=dev)
rec = torch.zeros((132, 5), dtype=torch.int64, device=dev)
cum0 = torch.zeros(133, dtype=torch.int32, device=dev)
def once(cum, mode):
    fsum.copy_(flush.sum()); torch.cuda.synchronize()
    m.run(w, cum, mode, 132, rec); torch.cuda.synchronize()
    r = rec.cpu().tolist()
    t0 = min(x[1] for x in r)
    return {int(x[0]): ((x[3] - t0) / 1e3, (x[3] - x[2]) / 1e3, int(x[4])) for x in r}   # smid -> (end us, stream us, units)
res = {"equal": [], "weighted": []}
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for _ in range(3): once(cum0, 0)
    runs = [once(cum0, 0) for _ in range(REPS)]
    sms = sorted(runs[0])
    # per-SM rate (units / stream us), averaged over the first half; check against the second half
    h = REPS // 2
    rate = {s: statistics.mean(r[s][2] / r[s][1] for r in runs[:h]) for s in sms}
    rate2 = {s: statistics.mean(r[s][2] / r[s][1] for r in runs[h:]) for s in sms}
    import math
    xa = [rate[s] for s in sms]; xb = [rate2[s] for s in sms]
    ma, mb = statistics.mean(xa), statistics.mean(xb)
    cov = sum((a - ma) * (b - mb) for a, b in zip(xa, xb)); corr = cov / math.sqrt(sum((a - ma) ** 2 for a in xa) * sum((b - mb) ** 2 for b in xb))
    ends = [max(r[s][0] for s in sms) for r in runs]
    meanend = [statistics.mean(r[s][0] for s in sms) for r in runs]
    print(f"equal split: kernel end median {statistics.median(ends):.2f} us, mean-CTA end {statistics.median(meanend):.2f} us; per-SM rate "
          f"min {min(xa):.3f} max {max(xa):.3f} mean {ma:.3f} units/us (cv {statistics.pstdev(xa) / ma * 100:.1f}%); half-vs-half corr {corr:.3f}", flush=True)
    # weighted split from the full-run mean rate
    rall = {s: statistics.mean(r[s][2] / r[s][1] for r in runs) for s in sms}
    tot = sum(rall.values())
    cumv = [0] * 133
    acc = 0.0
    for i in range(132):
        s = i
        acc += (rall.get(s, ma) / tot) * NU
        cumv[i + 1] = int(round(acc))
    cumv[132] = NU
    cum1 = torch.tensor(cumv, dtype=torch.int32, device=dev)
    for _ in range(3): once(cum1, 1)
    runs2 = [once(cum1, 1) for _ in range(REPS)]
    ends2 = [max(r[s][0] for s in sms) for r in runs2]
    print(f"weighted split (by smid): kernel end median {statistics.median(ends2):.2f} us (equal {statistics.median(ends):.2f}); "
          f"interleaved re-check below", flush=True)
    e_a, e_b = [], []
    for i in range(REPS):
        e_a.append(max(v[0] for v in once(cum0, 0).values())); e_b.append(max(v[0] for v in once(cum1, 1).values()))
    print(f"interleaved: equal {statistics.median(e_a):.2f} / weighted {statistics.median(e_b):.2f} us", flush=True)
    # GPC-ish structure: print rate by smid
    print("rate by smid:", " ".join(f"{s}:{rall[s]:.2f}" for s in sms[:132]))
    json.dump({"rate": rall, "ends": ends, "ends2": ends2}, open("/work/muse_decode_layer/dev/smr/smrate_last.json", "w"))
