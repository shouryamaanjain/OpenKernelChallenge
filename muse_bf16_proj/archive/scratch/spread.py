# Pure streaming: G CTAs (1/SM), each streams an equal contiguous chunk via per-warp cp.async rings.
# Records smid, first-data and end time per CTA; checks whether slow CTAs are the same SMs run to run.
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
__global__ void __launch_bounds__(512, 1) kern(const uint8_t* __restrict__ w, long long chunk, long long* tl, float* sink) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  long long t0 = gt();
  const uint8_t* base = w + (size_t)blockIdx.x * chunk;
  const int nu = (int)(chunk / 1536);
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * R * 1536;
  auto issue = [&](int n) {
    const uint8_t* p = base + (size_t)(warp + 16 * n) * 1536 + lane * 16;
    const uint32_t sb = ring + (n % R) * 1536;
    cp16(sb + lane * 16, p); cp16(sb + 512 + lane * 16, p + 512); cp16(sb + 1024 + lane * 16, p + 1024);
  };
  const int mine = (nu - warp + 15) / 16;
  for (int n = 0; n < R; n++) { if (n < mine) issue(n); cp_commit(); }
  float acc = 0.f; long long tf = 0;
  for (int n = 0; n < mine; n++) {
    cp_wait<R - 1>(); __syncwarp();
    if (n == 0) tf = gt();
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
  if (threadIdx.x == 0) {
    uint32_t smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    tl[blockIdx.x * 4 + 0] = smid; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = tf; tl[blockIdx.x * 4 + 3] = te;
  }
}
void run(torch::Tensor w, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t chunk, int64_t R) {
  auto st = at::cuda::getCurrentCUDAStream();
  int smem = 16 * R * 1536 + 4096;
  if (R == 3) { cudaFuncSetAttribute(kern<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200000);
    kern<3><<<G, 512, 200000, st>>>((const uint8_t*)w.data_ptr(), chunk, (long long*)tl.data_ptr(), (float*)sink.data_ptr()); }
  if (R == 6) { cudaFuncSetAttribute(kern<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200000);
    kern<6><<<G, 512, 200000, st>>>((const uint8_t*)w.data_ptr(), chunk, (long long*)tl.data_ptr(), (float*)sink.data_ptr()); }
}
'''
ext = load_inline("spread", cpp_sources="void run(torch::Tensor w, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t chunk, int64_t R);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
nsm = torch.cuda.get_device_properties(0).multi_processor_count
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
total = int(sys.argv[1]) if len(sys.argv) > 1 else 50_331_648
w = torch.randint(0, 255, (total + (1 << 20),), dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, device='cuda')
for G, R in ((nsm, 3), (nsm, 6), (128, 3)):
    chunk = (total // G) // 1536 * 1536
    tl = torch.zeros(G * 4, dtype=torch.int64, device='cuda')
    ends = []
    for rep in range(15):
        FL.sum(); torch.cuda.synchronize()
        ext.run(w, tl, sink, G, chunk, R); torch.cuda.synchronize()
        d = tl.view(G, 4).cpu()
        t0 = d[:, 1].min()
        ends.append({int(d[i, 0]): (float(d[i, 2] - t0) / 1e3, float(d[i, 3] - t0) / 1e3) for i in range(G)})
    # per-SM median end, and run-to-run consistency: correlation of end ranks between runs
    sms = sorted(ends[0].keys())
    med_end = {s: statistics.median(e[s][1] for e in ends if s in e) for s in sms}
    med_first = {s: statistics.median(e[s][0] for e in ends if s in e) for s in sms}
    allend = [max(v[1] for v in e.values()) for e in ends]
    import itertools
    def corr(a, b):
        ma, mb = statistics.mean(a), statistics.mean(b)
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b)); den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
        return num / den if den else 0
    cs = [corr([ends[i][s][1] for s in sms], [ends[j][s][1] for s in sms]) for i, j in itertools.combinations(range(1, 15), 2) if all(s in ends[i] and s in ends[j] for s in sms)]
    vals = sorted(med_end.values())
    print(f"G={G} R={R} chunk={chunk} | kernel end median {statistics.median(allend):.2f} | per-SM median end: min {vals[0]:.2f} p10 {vals[len(vals)//10]:.2f} med {vals[len(vals)//2]:.2f} p90 {vals[9*len(vals)//10]:.2f} max {vals[-1]:.2f} | first med {statistics.median(med_first.values()):.2f} | run-run end corr {statistics.mean(cs):.2f}")
    # print SM ids sorted by end, grouped in 8s
    order = sorted(sms, key=lambda s: med_end[s])
    print("  slowest SMs:", [(s, round(med_end[s], 2)) for s in order[-12:]])
    print("  fastest SMs:", [(s, round(med_end[s], 2)) for s in order[:8]])
    print("  by smid (end):", " ".join(f"{med_end[s]:.1f}" for s in sms))
