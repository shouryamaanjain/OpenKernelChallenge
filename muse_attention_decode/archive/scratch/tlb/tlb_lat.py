# Cold-L2 load latency: first touch of a 2 MB page (TLB miss?) vs a second line in the same page vs another page.
import torch, sys
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
__global__ void lat(const int* a, const long long* offs, int n, long long* out) {
  int acc = 0;
  for (int i = 0; i < n; i++) {
    long long t0 = clock64();
    int v = *(volatile const int*)(a + offs[i] + (acc & 0));
    acc += v;
    long long t1 = clock64();
    out[i] = t1 - t0;
  }
  out[n] = acc;
}
void run(torch::Tensor a, torch::Tensor offs, torch::Tensor out) {
  lat<<<1, 1>>>(a.data_ptr<int>(), reinterpret_cast<const long long*>(offs.data_ptr<int64_t>()), (int)offs.numel(), reinterpret_cast<long long*>(out.data_ptr<int64_t>()));
}
"""
m = load_inline("tlb_lat2", cpp_sources="void run(torch::Tensor a, torch::Tensor offs, torch::Tensor out);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
A = torch.ones(512 << 20 >> 2, dtype=torch.int32, device="cuda")   # 512 MB
B = torch.ones(384 << 20 >> 2, dtype=torch.float32, device="cuda")
MB = 1 << 18  # ints per MB
names = ["p0 line0", "p0 +4KB", "p0 +64KB", "p0 +1MB", "p1(+2MB) line0", "p1 +4KB", "p2(+4MB)", "p3(+6MB)", "+100MB", "+100MB+4KB", "p0 line0 again", "+200MB", "+300MB", "+400MB"]
offs = torch.tensor([0, 1024, 16384, MB, 2 * MB, 2 * MB + 1024, 4 * MB, 6 * MB, 100 * MB, 100 * MB + 1024, 0, 200 * MB, 300 * MB, 400 * MB], dtype=torch.int64, device="cuda")
out = torch.zeros(len(names) + 1, dtype=torch.int64, device="cuda")
res = []
for rep in range(8):
    B.sum(); torch.cuda.synchronize()
    m.run(A, offs, out); torch.cuda.synchronize()
    res.append(out[:-1].cpu())
r = torch.stack(res[2:]).double().median(0).values
for n, v in zip(names, r.tolist()):
    print(f"{n:16s} {v:7.0f} cyc")
