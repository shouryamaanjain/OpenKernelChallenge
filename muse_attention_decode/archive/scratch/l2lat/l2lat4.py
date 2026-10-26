import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int NLD>
__global__ void k(float* buf, int* ctr, long long* out, int write_first, int same) {
  float4* b4 = reinterpret_cast<float4*>(buf);
  if (write_first) {
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) b4[(size_t)blockIdx.x * 1024 + i] = make_float4(blockIdx.x, i, 1.f, 2.f);
    __threadfence();
  }
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) { int o = atomicAdd(ctr, 1); last = (o == gridDim.x - 1); if (last) *ctr = 0; }
  __syncthreads();
  if (!last) return;
  __threadfence();
  float acc = 0.f;
  for (int rep = 0; rep < 4; rep++) {
    __syncthreads();
    long long t0 = gtime();
    long long c0 = clock64();
    float4 v[NLD];
    const float4* base = b4 + (threadIdx.x & 1023);
    const size_t st = (size_t)7 * 1024 * 16;
    if (NLD == 16) {
      #define LDQ(i) "ld.global.cg.v4.f32 {%" #i "_0, ...}"
      const float4* pp[16];
      #pragma unroll
      for (int u = 0; u < 16; u++) pp[u] = base + (size_t)((u * 7 + (same ? 0 : rep * 3)) % gridDim.x) * 1024;
      asm volatile(
        "ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%64];\n"
        "ld.global.cg.v4.f32 {%4,%5,%6,%7}, [%65];\n"
        "ld.global.cg.v4.f32 {%8,%9,%10,%11}, [%66];\n"
        "ld.global.cg.v4.f32 {%12,%13,%14,%15}, [%67];\n"
        "ld.global.cg.v4.f32 {%16,%17,%18,%19}, [%68];\n"
        "ld.global.cg.v4.f32 {%20,%21,%22,%23}, [%69];\n"
        "ld.global.cg.v4.f32 {%24,%25,%26,%27}, [%70];\n"
        "ld.global.cg.v4.f32 {%28,%29,%30,%31}, [%71];\n"
        "ld.global.cg.v4.f32 {%32,%33,%34,%35}, [%72];\n"
        "ld.global.cg.v4.f32 {%36,%37,%38,%39}, [%73];\n"
        "ld.global.cg.v4.f32 {%40,%41,%42,%43}, [%74];\n"
        "ld.global.cg.v4.f32 {%44,%45,%46,%47}, [%75];\n"
        "ld.global.cg.v4.f32 {%48,%49,%50,%51}, [%76];\n"
        "ld.global.cg.v4.f32 {%52,%53,%54,%55}, [%77];\n"
        "ld.global.cg.v4.f32 {%56,%57,%58,%59}, [%78];\n"
        "ld.global.cg.v4.f32 {%60,%61,%62,%63}, [%79];\n"
        : "=f"(v[0].x), "=f"(v[0].y), "=f"(v[0].z), "=f"(v[0].w), "=f"(v[1].x), "=f"(v[1].y), "=f"(v[1].z), "=f"(v[1].w),
          "=f"(v[2].x), "=f"(v[2].y), "=f"(v[2].z), "=f"(v[2].w), "=f"(v[3].x), "=f"(v[3].y), "=f"(v[3].z), "=f"(v[3].w),
          "=f"(v[4].x), "=f"(v[4].y), "=f"(v[4].z), "=f"(v[4].w), "=f"(v[5].x), "=f"(v[5].y), "=f"(v[5].z), "=f"(v[5].w),
          "=f"(v[6].x), "=f"(v[6].y), "=f"(v[6].z), "=f"(v[6].w), "=f"(v[7].x), "=f"(v[7].y), "=f"(v[7].z), "=f"(v[7].w),
          "=f"(v[8].x), "=f"(v[8].y), "=f"(v[8].z), "=f"(v[8].w), "=f"(v[9].x), "=f"(v[9].y), "=f"(v[9].z), "=f"(v[9].w),
          "=f"(v[10].x), "=f"(v[10].y), "=f"(v[10].z), "=f"(v[10].w), "=f"(v[11].x), "=f"(v[11].y), "=f"(v[11].z), "=f"(v[11].w),
          "=f"(v[12].x), "=f"(v[12].y), "=f"(v[12].z), "=f"(v[12].w), "=f"(v[13].x), "=f"(v[13].y), "=f"(v[13].z), "=f"(v[13].w),
          "=f"(v[14].x), "=f"(v[14].y), "=f"(v[14].z), "=f"(v[14].w), "=f"(v[15].x), "=f"(v[15].y), "=f"(v[15].z), "=f"(v[15].w)
        : "l"(pp[0]), "l"(pp[1]), "l"(pp[2]), "l"(pp[3]), "l"(pp[4]), "l"(pp[5]), "l"(pp[6]), "l"(pp[7]),
          "l"(pp[8]), "l"(pp[9]), "l"(pp[10]), "l"(pp[11]), "l"(pp[12]), "l"(pp[13]), "l"(pp[14]), "l"(pp[15]));
    } else {
      #pragma unroll
      for (int u = 0; u < NLD; u++) v[u] = __ldcg(base + (size_t)((u * 7 + (same ? 0 : rep * 3)) % gridDim.x) * 1024);
    }
    #pragma unroll
    for (int u = 0; u < NLD; u++) acc += v[u].x + v[u].y * v[u].z;
    long long c1 = clock64();
    __syncthreads();
    long long t1 = gtime();
    if (threadIdx.x == 0) { out[rep * 2] = t1 - t0; out[rep * 2 + 1] = c1 - c0; }
  }
  if (acc == 1234.f) out[15] = 1;
}
// pointer chase over L2-resident lines
__global__ void chase(const int* nxt, long long* out, int steps) {
  int i = 0;
  long long c0 = clock64();
  for (int s = 0; s < steps; s++) i = __ldcg(nxt + i);
  long long c1 = clock64();
  out[0] = c1 - c0; out[1] = i;
}
void run(torch::Tensor buf, torch::Tensor ctr, torch::Tensor out, int64_t nld, int64_t grid, int64_t threads, int64_t wf, int64_t same) {
  auto st = at::cuda::getCurrentCUDAStream();
  long long* o = reinterpret_cast<long long*>(out.data_ptr<int64_t>());
  if (nld == 1) k<1><<<grid, threads, 0, st>>>(buf.data_ptr<float>(), ctr.data_ptr<int>(), o, wf, same);
  if (nld == 4) k<4><<<grid, threads, 0, st>>>(buf.data_ptr<float>(), ctr.data_ptr<int>(), o, wf, same);
  if (nld == 16) k<16><<<grid, threads, 0, st>>>(buf.data_ptr<float>(), ctr.data_ptr<int>(), o, wf, same);
}
void run_chase(torch::Tensor nxt, torch::Tensor out, int64_t steps) {
  chase<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(nxt.data_ptr<int>(), reinterpret_cast<long long*>(out.data_ptr<int64_t>()), steps);
}
"""
m = load_inline("l2lat5", cpp_sources="void run(torch::Tensor buf, torch::Tensor ctr, torch::Tensor out, int64_t nld, int64_t grid, int64_t threads, int64_t wf, int64_t same);\nvoid run_chase(torch::Tensor nxt, torch::Tensor out, int64_t steps);",
                cuda_sources=src, functions=["run", "run_chase"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
grid = 120
buf = torch.zeros(grid * 1024 * 4, device="cuda")
ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
out = torch.zeros(16, dtype=torch.int64, device="cuda")
flush = torch.ones(64 << 20, device="cuda")
for wf in (1, 0):
    for nld in (16,):
        for threads in (32, 128, 512):
            res = []
            for r in range(5):
                flush.sum(); torch.cuda.synchronize()
                if not wf:   # warm the buffer into L2 with a separate kernel
                    buf.add_(0.0); torch.cuda.synchronize()
                m.run(buf, ctr, out, nld, grid, threads, wf, 0); torch.cuda.synchronize()
                res.append(out[:8].tolist())
            med = [sorted(x[i] for x in res)[2] for i in range(8)]
            print(f"write_in_kernel {wf} nld {nld:2d} threads {threads:3d}: per rep (ns, clk):", [(med[2*i], med[2*i+1]) for i in range(4)])
# pointer chase: 4096 lines (512 KB) random permutation, warm in L2
n = 4096
perm = torch.randperm(n)
nxt = torch.zeros(n * 32, dtype=torch.int32)
order = perm.tolist()
for a, b in zip(order, order[1:] + order[:1]):
    nxt[a * 32] = b * 32
nxt = nxt.cuda()
for warm in (0, 1):
    flush.sum(); torch.cuda.synchronize()
    if warm:
        m.run_chase(nxt, out, 4096); torch.cuda.synchronize()
    m.run_chase(nxt, out, 2000); torch.cuda.synchronize()
    print("chase warm" if warm else "chase cold", out[0].item() / 2000, "clk/step")
