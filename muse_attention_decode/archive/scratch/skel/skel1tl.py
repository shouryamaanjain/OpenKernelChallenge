# Floor of the decode1-sliding dependency chain: seq_len -> page-table entries -> K/V rows (-> cluster merge -> store),
# no math. Graph replays after an L2 flush, minus a trivial graph (like abtime).
import sys, json, importlib.util, statistics, torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define ST(i) do { if (threadIdx.x == 0) ph[blockIdx.x * 16 + (i)] = gtime(); } while (0)
__device__ __forceinline__ unsigned su(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpa16(unsigned d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(s) : "memory"); }
__device__ __forceinline__ void cpa4(unsigned d, const void* s) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(d), "l"(s) : "memory"); }
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
// mode bit 0: s from the shape (speculative) instead of loading seq_lens first
// mode bit 1: cluster merge (DSMEM push to rank 0 + mbarrier)
// mode bit 2: also load the qkv row (2.5 KB) at the start
__global__ void __launch_bounds__(512, 1) skel(const int* seq_lens, const int* ptab, const uint8_t* kc, const uint8_t* vc,
                                               const __nv_bfloat16* qkv, float* out, int window, int max_pages, int mode, int nthr_gather, long long* ph) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ int idx[2048];
  __shared__ __align__(8) unsigned long long rxbar;
  __shared__ __align__(16) float part[16][4];
  ST(0);
  const int tid = threadIdx.x;
  unsigned rank; asm volatile("mov.u32 %0, %cluster_ctarank;" : "=r"(rank));
  unsigned nr; asm volatile("mov.u32 %0, %cluster_nctarank;" : "=r"(nr));
  const int C = gridDim.x;   // all CTAs (one cluster or several)
  const int cta = blockIdx.x;
  if ((mode & 2) && tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(&rxbar)), "r"(1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (rank == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(&rxbar)), "r"((nr - 1) * 16) : "memory");
  }
  if (mode & 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  if ((mode & 4) && tid < 160) cpa16(su(sm + 64 * 1024 + tid * 16), qkv + tid * 8);
  int s;
  if (mode & 1) s = max_pages - 1;   // fixed-length speculation (checked below)
  else s = __ldg(seq_lens);
  if (!(mode & 1)) { if (tid == 0 && s > 0) ST(1); }
  const int per = window / C, lo = s - window + 1 + cta * per;
  // page-table entries of this CTA's keys
  for (int k = tid; k < per; k += blockDim.x) cpa4(su(idx + k), ptab + lo + k);
  commit();
  if (mode & 1) { const int s2 = __ldg(seq_lens); if (s2 != s) { if (tid == 0) out[cta] = -1.f; return; } }
  wait0();
  __syncthreads();
  ST(2);
  // gathers: K and V rows (128 B each, both heads) of each key, 16 B per cp.async
  if (tid < nthr_gather) {
    for (int u = tid; u < per * 8; u += nthr_gather) {
      const int k = u >> 3, c = u & 7;
      const long long r = idx[k];
      cpa16(su(sm + k * 128 + c * 16), kc + r * 128 + c * 16);
      cpa16(su(sm + 32768 + k * 128 + c * 16), vc + r * 128 + c * 16);
    }
  }
  ST(3);
  commit(); wait0();
  __syncthreads();
  ST(4);
  // "math": one dependent read of every 16-byte chunk
  float acc = 0.f;
  for (int u = tid; u < per * 16; u += blockDim.x) acc += (float)sm[(u >> 3) * 128 + (u & 7) * 16 + (u >> 15)];
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  if (mode & 2) {
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (rank != 0 && tid == 0) {   // push 16 bytes to rank 0
      unsigned dst, bar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(dst) : "r"(su(&part[rank][0])));
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(bar) : "r"(su(&rxbar)));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %1, %1, %1}, [%2];\n" :: "r"(dst), "f"(acc), "r"(bar) : "memory");
    }
    if (rank == 0) {
      asm volatile("{\n.reg .pred P;\nW: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0;\n@!P bra W;\n}\n" :: "r"(su(&rxbar)) : "memory");
      float t = acc;
      ST(5);
      for (int r = 1; r < (int)nr; r++) t += part[r][0];
      if (tid < 128) out[cta * 128 + tid] = t;   // "the output"
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
    ST(6);
  } else {
    if (tid < 128) out[cta * 128 + tid] = acc;
  }
}
void run(torch::Tensor seq_lens, torch::Tensor ptab, torch::Tensor kc, torch::Tensor vc, torch::Tensor qkv, torch::Tensor out,
         int64_t ncta, int64_t cluster, int64_t nthr, int64_t window, int64_t mode, int64_t nthr_gather, torch::Tensor ph) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ncta, 1, 1); cfg.blockDim = dim3(nthr, 1, 1); cfg.dynamicSmemBytes = 80 * 1024; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cluster; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaFuncSetAttribute(skel, cudaFuncAttributeMaxDynamicSharedMemorySize, 80 * 1024);
  cudaFuncSetAttribute(skel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchKernelEx(&cfg, skel, seq_lens.data_ptr<int>(), ptab.data_ptr<int>(), (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(),
                     (const __nv_bfloat16*)qkv.data_ptr(), out.data_ptr<float>(), (int)window, (int)ptab.size(1), (int)mode, (int)nthr_gather, (long long*)ph.data_ptr());
}
"""
cpp = "void run(torch::Tensor seq_lens, torch::Tensor ptab, torch::Tensor kc, torch::Tensor vc, torch::Tensor qkv, torch::Tensor out, int64_t ncta, int64_t cluster, int64_t nthr, int64_t window, int64_t mode, int64_t nthr_gather, torch::Tensor ph);"
mod = load_inline("skel1_v5", cpp_sources=cpp, cuda_sources=src, functions=["run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
case = {k: v for k, v in cases[0].items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
out = torch.zeros(64 * 128, dtype=torch.float32, device="cuda")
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

ph = torch.zeros(256 * 16, dtype=torch.int64, device="cuda")
names = {0: "start", 1: "s landed", 2: "idx landed", 3: "gathers issued", 4: "kv landed", 5: "rx landed (rank0)", 6: "end barrier"}
for c in [(16, 16, 512, 2048, 2, 512), (16, 16, 128, 2048, 2, 128), (16, 16, 512, 2048, 3, 512)]:
    g = graph(lambda c=c: mod.run(data["seq_lens"], data["page_table"], kc, vc, data["qkv"], out, *c, ph))
    runs = []
    for r in range(15):
        flush.sum(); ph.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        P = ph.view(-1, 16)[:c[0]].cpu().double()
        t0 = P[:, 0].min()
        runs.append({k: ((P[:, k][P[:, k] > 0] - t0) / 1e3) for k in names})
    print("config", c)
    for k, n in names.items():
        vals = [r[k] for r in runs if r[k].numel() > 0]
        if not vals: continue
        print(f"  {n:20s} p50 {statistics.median(v.median().item() for v in vals):5.2f}  max {statistics.median(v.max().item() for v in vals):5.2f}")
