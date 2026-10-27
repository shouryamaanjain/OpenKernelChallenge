# decode1-full floor: cluster-free CTAs over all SMs, chunked keys, pipelined gathers (page-table entries IDX tiles ahead,
# gathers G tiles ahead), trivial math, then an LL (data+flag 8-byte) partial per CTA polled by 16 owner CTAs (one row each).
import sys, json, importlib.util, statistics, torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define ST_(i) do { if (threadIdx.x == 0) ph[blockIdx.x * 8 + (i)] = gtime(); } while (0)
__device__ __forceinline__ unsigned su(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpa16(unsigned d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(s) : "memory"); }
__device__ __forceinline__ void cpa4z(unsigned d, const void* s, int n) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(d), "l"(s), "r"(n) : "memory"); }
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void waitg() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
constexpr int TILE = 64, ST = 4, NT = 128;
// grid: ncta CTAs; CTA q handles keys [q*chunk, (q+1)*chunk) of request 0 (both kv heads); 16 rows of output
__global__ void __launch_bounds__(NT, 2) skel(const int* seq_lens, const int* ptab, const uint8_t* kc, const uint8_t* vc,
                                             float* out, uint4* ll, int chunk, int maxpos, int mode, long long* ph) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ int idx[2 * ST][TILE];
  ST_(0);
  const int tid = threadIdx.x, q = blockIdx.x, nq = gridDim.x;
  if (mode & 32) {
    if (q < 16) for (int u = tid; u < nq * 17; u += 8 * NT) asm volatile("prefetch.global.L2 [%0];" :: "l"(ll + ((size_t)q * nq) * 17 + u));
    if (tid < 16) asm volatile("prefetch.global.L2 [%0];" :: "l"(ll + ((size_t)tid * nq + q) * 17));
  }
  const int s = __ldg(seq_lens);
  const int p0 = q * chunk;
  const int p1 = min(p0 + chunk, s + 1);
  const int ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && tid < TILE) { const int pos = p0 + tl * TILE + tid; cpa4z(su(&idx[tl % (2 * ST)][tid]), ptab + min(pos, maxpos - 1), pos < p1 ? 4 : 0); }
  };
  auto issue_g = [&](int tl) {
    if (tl >= ntiles) return;
    const int w = tid >> 5, l = tid & 31, fc = l & 7;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      const int tk = 4 * w + (l >> 3) + 16 * k;
      const long long r = idx[tl % (2 * ST)][tk];
      const unsigned d = su(sm + (tl % ST) * TILE * 256 + tk * 256 + fc * 16);
      cpa16(d, kc + r * 128 + fc * 16);
      cpa16(d + 128, vc + r * 128 + fc * 16);
    }
  };
  for (int tl = 0; tl < 2 * ST - 1; tl++) issue_idx(tl);
  commit();
  waitg<0>(); __syncthreads();
  for (int tl = 0; tl < ST - 1; tl++) { issue_g(tl); commit(); }
  float acc = 0.f;
  for (int it = 0; it < ntiles; it++) {
    waitg<ST - 2>(); __syncthreads();
    issue_g(it + ST - 1); issue_idx(it + 2 * ST - 1); commit();
    const uint8_t* t = sm + (it % ST) * TILE * 256;
    acc += (float)t[(tid & 63) * 256 + (tid >> 6) * 128 + (it & 127)];
  }
  ST_(1);
  if (mode & 1) { if (q < 16) out[q * 128 + tid] = acc; return; }
  // partial: 16 rows x 34 LL lines (64 f16 dims + m, l as 8 payload bytes per 16-byte line); thread tid < 16*34 writes one line... 128 threads
  for (int u = tid; u < 16 * 17; u += NT) {
    const int row = u / 17, ln = u % 17;
    uint4 v;
    v.x = __float_as_uint(acc + row); v.y = 1u; v.z = __float_as_uint(acc + ln); v.w = 1u;
    uint4* dst = ll + ((size_t)row * nq + q) * 17 + ln;
    asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  }
  ST_(2);
  if (mode & 4) {
    __syncthreads();
    if (tid < 16) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;\n" :: "l"(reinterpret_cast<unsigned*>(ll + 16 * 264 * 17) + tid * 32) : "memory");
  }
  if (q < 16) {   // owner of row q: every thread loads its lines at once (independent loads), then re-polls the stale ones
    const int row = q;
    float sum = 0.f;
    constexpr int MAXL = 18;   // lines per thread: ceil(264 * 17 / 128)
    const int nl = nq * 17;
    if (mode & 4) {   // wait until every CTA bumped this row's counter, then reset it
      unsigned* cnt = reinterpret_cast<unsigned*>(ll + 16 * 264 * 17) + row * 32;
      if (tid == 0) {
        unsigned c;
        do { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(cnt) : "memory"); } while (c < (unsigned)nq);
        *cnt = 0;
      }
      __syncthreads();
      ST_(3);
    }
    constexpr int BL = 18;   // lines per batch per thread (registers)
    for (int i0 = 0; i0 < MAXL; i0 += BL) {
      uint4 v[BL];
      bool pend[BL];
      #pragma unroll
      for (int i = 0; i < BL; i++) pend[i] = tid + (i0 + i) * NT < nl;
      bool any = true;
      while (any) {
        #pragma unroll
        for (int i = 0; i < BL; i++)
          if (pend[i]) {
            const uint4* srcp = ll + ((size_t)row * nq) * 17 + tid + (i0 + i) * NT;
            asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v[i].x), "=r"(v[i].y), "=r"(v[i].z), "=r"(v[i].w) : "l"(srcp) : "memory");
          }
        any = false;
        #pragma unroll
        for (int i = 0; i < BL; i++)
          if (pend[i]) {
            if ((v[i].y == 1u && v[i].w == 1u) || (mode & 16)) {
              sum += __uint_as_float(v[i].x) + __uint_as_float(v[i].z);
              uint4* srcp = ll + ((size_t)row * nq) * 17 + tid + (i0 + i) * NT;
              if (!(mode & 8)) asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(srcp), "r"(0u), "r"(0u), "r"(0u), "r"(0u) : "memory");
              pend[i] = false;
            } else any = true;
          }
      }
    }
    ST_(4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    if ((tid & 31) < 16) out[row * 128 + tid] = sum;
  }
}
void run(torch::Tensor seq_lens, torch::Tensor ptab, torch::Tensor kc, torch::Tensor vc, torch::Tensor out, torch::Tensor ll,
         int64_t ncta, int64_t mode, torch::Tensor ph) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int maxpos = ptab.size(1);
  const int chunk = (maxpos + ncta - 1) / ncta;
  const int smem = ST * TILE * 256;
  cudaFuncSetAttribute(skel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  skel<<<ncta, NT, smem, st>>>(seq_lens.data_ptr<int>(), ptab.data_ptr<int>(), (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(),
                               out.data_ptr<float>(), (uint4*)ll.data_ptr(), chunk, maxpos, (int)mode, (long long*)ph.data_ptr());
}
"""
cpp = "void run(torch::Tensor seq_lens, torch::Tensor ptab, torch::Tensor kc, torch::Tensor vc, torch::Tensor out, torch::Tensor ll, int64_t ncta, int64_t mode, torch::Tensor ph);"
mod = load_inline("skel_f1_v11", cpp_sources=cpp, cuda_sources=src, functions=["run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
case = {k: v for k, v in cases[1].items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
out = torch.zeros(16 * 128, dtype=torch.float32, device="cuda")
ll = torch.zeros(16 * 264 * 17 * 4 + 16 * 32, dtype=torch.int32, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda")
gb = graph(lambda: x.add_(1))
kc = data["k_cache"].view(torch.uint8); vc = data["v_cache"].view(torch.uint8)
spec = importlib.util.spec_from_file_location("impl", "/work/muse_attention_decode/sub_v221.py")
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)

ph = torch.zeros(264 * 8, dtype=torch.int64, device="cuda")
names = {0: "start", 1: "loop end", 2: "LL written", 3: "owner: counter full", 4: "owner: reads done"}
for c in [(132, 4), (132, 4 | 32), (132, 16 | 32)]:
    g = graph(lambda c=c: mod.run(data["seq_lens"], data["page_table"], kc, vc, out, ll, c[0], c[1], ph))
    runs = []
    for r in range(15):
        flush.sum(); ph.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        P = ph.view(-1, 8)[:c[0]].cpu().double()
        t0 = P[:, 0].min()
        runs.append({k: ((P[:, k][P[:, k] > 0] - t0) / 1e3) for k in names})
    print("config", c)
    for k, n in names.items():
        vals = [r[k] for r in runs if r[k].numel() > 0]
        if not vals: continue
        print(f"  {n:22s} min {statistics.median(v.min().item() for v in vals):5.2f} p50 {statistics.median(v.median().item() for v in vals):5.2f}  max {statistics.median(v.max().item() for v in vals):5.2f}")
