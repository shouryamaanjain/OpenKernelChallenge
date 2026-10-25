# L2 atomic throughput: G CTAs each add P floats (as red.v4.f32, or u64 atom.add with return) into a region shared by S CTAs
import torch, statistics, fcntl
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__global__ void __launch_bounds__(512) kred(float* ws, int P, int S, int reps) {
  const int g = blockIdx.x / S;   // group: S CTAs share a region of P floats
  float* base = ws + (size_t)g * P;
  for (int r = 0; r < reps; r++)
  for (int i = threadIdx.x * 4; i < P; i += 512 * 4) {
    asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(base + i), "f"(1.f), "f"(2.f), "f"(3.f), "f"(4.f) : "memory");
  }
}
__global__ void __launch_bounds__(512) kred1(float* ws, int P, int S, int reps) {
  const int g = blockIdx.x / S;
  float* base = ws + (size_t)g * P;
  for (int r = 0; r < reps; r++)
  for (int i = threadIdx.x; i < P; i += 512) atomicAdd(base + i, 1.f);
}
__global__ void __launch_bounds__(512) ku64(unsigned long long* ws, int P, int S, unsigned long long* sink, int reps) {
  const int g = blockIdx.x / S;
  unsigned long long* base = ws + (size_t)g * P;
  unsigned long long acc = 0;
  for (int r = 0; r < reps; r++)
  for (int i = threadIdx.x; i < P; i += 512) acc += atomicAdd(base + i, 1ull);
  if (acc == 0x123456789ull) sink[0] = acc;
}
__global__ void __launch_bounds__(512) kst(float* ws, int P, int S, int reps) {
  float* base = ws + (size_t)blockIdx.x * P;
  for (int r = 0; r < reps; r++)
  for (int i = threadIdx.x * 4; i < P; i += 512 * 4) *(float4*)(base + i) = make_float4(1.f, 2.f, 3.f, 4.f);
}
void run(int64_t kind, torch::Tensor ws, int64_t G, int64_t P, int64_t S, int64_t reps) {
  auto st = at::cuda::getCurrentCUDAStream();
  if (kind == 0) kred<<<(int)G, 512, 0, st>>>((float*)ws.data_ptr(), (int)P, (int)S, (int)reps);
  else if (kind == 1) kred1<<<(int)G, 512, 0, st>>>((float*)ws.data_ptr(), (int)P, (int)S, (int)reps);
  else if (kind == 2) ku64<<<(int)G, 512, 0, st>>>((unsigned long long*)ws.data_ptr(), (int)P, (int)S, (unsigned long long*)ws.data_ptr() + (64 << 20) / 8 - 1, (int)reps);
  else kst<<<(int)G, 512, 0, st>>>((float*)ws.data_ptr(), (int)P, (int)S, (int)reps);
}
"""
ext = load_inline("atomtp", cpp_sources="void run(int64_t kind, torch::Tensor ws, int64_t G, int64_t P, int64_t S, int64_t reps);", cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
ws = torch.zeros(64 << 20, dtype=torch.uint8, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
def tm(fn, reps=7):
    ts = []
    for _ in range(reps):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)
R = 40
for (P, S) in ((2048, 16), (4096, 16), (8192, 16), (4096, 32), (8192, 8), (16384, 8), (4096, 1)):
    G = 128
    line = []
    for kind, nm in ((3, "st.v4"), (0, "red.v4"), (1, "red.f32"), (2, "u64ret")):
        t = (tm(lambda kind=kind: ext.run(kind, ws, G, P, S, R)) - tm(lambda kind=kind: ext.run(kind, ws, G, P, S, 0))) / R
        line.append(f"{nm} {t:.2f}us ({G * P / t / 1e3:.0f} Gelem/s)")
    print(f"G={G} P={P} floats/CTA, {S} CTAs/region: " + " | ".join(line), flush=True)
