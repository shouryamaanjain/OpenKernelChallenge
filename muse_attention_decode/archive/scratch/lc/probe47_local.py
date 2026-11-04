import torch


# ======================================================== probe47: H200 launch-property cost of one-kernel graph replays
def _probe47():
    import statistics as _st
    from torch.utils.cpp_extension import load_inline as _li
    _CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
struct Big { long long v[120]; };
__global__ void k0(float* out) { if (threadIdx.x == 0) out[blockIdx.x] = 1.f; }
__global__ void kbig(float* out, Big b) { if (threadIdx.x == 0) out[blockIdx.x] = (float)b.v[blockIdx.x & 63]; }
extern __shared__ char dsm[];
__global__ void ksm(float* out) { if (threadIdx.x == 0) { dsm[0] = 1; out[blockIdx.x] = dsm[0]; } }
__global__ void kpdl(float* out) { asm volatile("griddepcontrol.wait;" ::: "memory"); if (threadIdx.x == 0) out[blockIdx.x] = 2.f; }
void launch(torch::Tensor out, int64_t kind, int64_t grid, int64_t block, int64_t cluster, int64_t smem, int64_t pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1); cfg.blockDim = dim3(block, 1, 1);
  cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2]; int na = 0;
  if (cluster > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = cluster; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1; na++;
  }
  if (pdl) { at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[na].val.programmaticStreamSerializationAllowed = 1; na++; }
  cfg.attrs = at; cfg.numAttrs = na;
  float* o = out.data_ptr<float>();
  if (kind == 0) { cudaFuncSetAttribute(k0, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaLaunchKernelEx(&cfg, k0, o); }
  else if (kind == 1) {
    cudaFuncSetAttribute(ksm, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(ksm, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, ksm, o);
  } else if (kind == 2) {
    Big b; for (int i = 0; i < 120; i++) b.v[i] = i;
    cudaFuncSetAttribute(kbig, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, kbig, o, b);
  } else { cudaFuncSetAttribute(kpdl, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaLaunchKernelEx(&cfg, kpdl, o); }
}
"""
    _m = _li("attn_lc_probe47_v1", cpp_sources="void launch(torch::Tensor out, int64_t kind, int64_t grid, int64_t block, int64_t cluster, int64_t smem, int64_t pdl);",
             cuda_sources=_CU, functions=["launch"], verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    dev = torch.device("cuda")
    out = torch.zeros(4096, device=dev)
    V = [("plain32x256", [(0, 32, 256, 1, 0, 0)]), ("clu16_32x256", [(0, 32, 256, 16, 0, 0)]),
         ("sm100K_32x256", [(1, 32, 256, 1, 100 * 1024, 0)]), ("sm200K_32x256", [(1, 32, 256, 1, 200 * 1024, 0)]),
         ("clu16_sm200K_32x256", [(1, 32, 256, 16, 200 * 1024, 0)]), ("big960_32x256", [(2, 32, 256, 1, 0, 0)]),
         ("plain264x384", [(0, 264, 384, 1, 0, 0)]), ("clu16_sm100K_224x128", [(1, 224, 128, 16, 100 * 1024, 0)]),
         ("clu4_sm220K_120x512", [(1, 120, 512, 4, 220 * 1024, 0)]), ("sm225K_132x512", [(1, 132, 512, 1, 225 * 1024, 0)]),
         ("pdl_32x256", [(3, 32, 256, 1, 0, 1)]), ("two_plain", [(0, 32, 256, 1, 0, 0), (0, 32, 256, 1, 0, 0)]),
         ("two_clu16_sm200K", [(1, 32, 256, 16, 200 * 1024, 0), (1, 32, 256, 16, 200 * 1024, 0)]),
         ("plain32x256_dup", [(0, 32, 256, 1, 0, 0)])]
    graphs = []
    for name, ls in V:
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                for a in ls: _m.launch(out, *a)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for a in ls: _m.launch(out, *a)
        torch.cuda.synchronize(); graphs.append(g)
    flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)
    for gated in (True, False):
        ev = [[] for _ in graphs]
        for r in range(400):
            order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
            for i in order:
                flush.sum()
                if gated: torch.cuda._sleep(40000)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); graphs[i].replay(); b.record()
                ev[i].append((a, b))
            if r % 50 == 49: torch.cuda.synchronize()
        torch.cuda.synchronize()
        med = [_st.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
        print(f"P47 {'gated' if gated else 'ungated'} (us, e2e median of 400 replays; delta vs plain32x256)", flush=True)
        for (n, _), mm in zip(V, med):
            print(f"P47   {n:24s} {mm:7.2f}  {mm - med[0]:+6.2f}", flush=True)


try:
    _probe47()
except Exception as _e:
    print("P47 failed", repr(_e)[:400], flush=True)
