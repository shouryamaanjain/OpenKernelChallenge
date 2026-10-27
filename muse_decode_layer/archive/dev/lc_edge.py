"""Does a programmatic graph edge from a cuBLAS kernel's LAUNCH-COMPLETION port let our next (PDL) kernel start before
the GEMM ends, with griddepcontrol.wait still waiting for the GEMM's results? cuBLAS kernels never trigger
launch_dependents, so our kernels after them start cold. Inside stream capture we rewrite the stream's capture
dependencies (cudaStreamUpdateCaptureDependencies, edge data {from_port = LaunchCompletion, type = Programmatic}).
Probe kernel: per block, globaltimer at entry and after griddepcontrol.wait, then checks the GEMM output rows.
python lc_edge.py  (inside the okc container; takes the GPU lock)"""
import fcntl, statistics, torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__global__ void probe_kernel(const float* __restrict__ g, int n, const float* __restrict__ expect, unsigned long long* ts, int* bad) {
  const unsigned long long t0 = gtime();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const unsigned long long t1 = gtime();
  int b = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    if (fabsf(g[i] - expect[i]) > 1e-3f * (1.f + fabsf(expect[i]))) b++;
  if (b) atomicAdd(bad, b);
  if (threadIdx.x == 0) { ts[2 * blockIdx.x] = t0; ts[2 * blockIdx.x + 1] = t1; }
}
__global__ void stamp_kernel(unsigned long long* ts) { if (threadIdx.x == 0 && blockIdx.x == 0) ts[0] = gtime(); }
// mode 0: plain PDL launch (edge type programmatic from the default programmatic port -> launches at GEMM completion)
// mode 1: rewrite the capture dependency to {LaunchCompletion, Programmatic} first, then the PDL launch
// mode 2: rewrite, then a launch WITHOUT the PDL attribute
int64_t launch_probe(torch::Tensor g, torch::Tensor expect, torch::Tensor ts, torch::Tensor bad, int64_t mode, int64_t grid) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  int64_t rc = 0;
  if (mode >= 1) {
    cudaStreamCaptureStatus cs; const cudaGraphNode_t* deps = nullptr; const cudaGraphEdgeData* ed = nullptr; size_t nd = 0;
    cudaError_t e = cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, &ed, &nd);
    if (e != cudaSuccess) return -100 - (int)e;
    if (cs == cudaStreamCaptureStatusActive && nd >= 1) {
      std::vector<cudaGraphNode_t> d(deps, deps + nd);
      std::vector<cudaGraphEdgeData> nde(nd);
      for (size_t i = 0; i < nd; i++) {
        memset(&nde[i], 0, sizeof(cudaGraphEdgeData));
        cudaGraphNodeType ty; cudaGraphNodeGetType(d[i], &ty);
        if (ty == cudaGraphNodeTypeKernel) { nde[i].from_port = cudaGraphKernelNodePortLaunchCompletion; nde[i].type = cudaGraphDependencyTypeProgrammatic; rc++; }
      }
      e = cudaStreamUpdateCaptureDependencies(st, d.data(), nde.data(), nd, cudaStreamSetCaptureDependencies);
      if (e != cudaSuccess) return -200 - (int)e;
    }
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(256); cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = (mode == 2) ? 0 : 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, probe_kernel, (const float*)g.data_ptr<float>(), (int)g.numel(), (const float*)expect.data_ptr<float>(),
                                     (unsigned long long*)ts.data_ptr<int64_t>(), bad.data_ptr<int>());
  if (e != cudaSuccess) return -300 - (int)e;
  return rc;
}
void stamp(torch::Tensor ts) { stamp_kernel<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>((unsigned long long*)ts.data_ptr<int64_t>()); }
"""
m = load_inline("lc_edge", cpp_sources="int64_t launch_probe(torch::Tensor g, torch::Tensor expect, torch::Tensor ts, torch::Tensor bad, int64_t mode, int64_t grid);\nvoid stamp(torch::Tensor ts);",
                cuda_sources=SRC, functions=["launch_probe", "stamp"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
dev = "cuda"
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
T, N, K = 128, 8192, 4096   # the unpooler at T = 128
w = (torch.randn(N, K, device=dev) / K ** 0.5).to(torch.bfloat16)
x = torch.randn(T, K, device=dev).to(torch.bfloat16)
o = torch.empty(T, N, device=dev, dtype=torch.float32)
expect = torch.mm(x.float(), w.float().t())
G = 132
for mode in (0, 1, 2):
    ts = torch.zeros(2 * G, dtype=torch.int64, device=dev)
    st0 = torch.zeros(1, dtype=torch.int64, device=dev)
    bad = torch.zeros(1, dtype=torch.int32, device=dev)
    rcs = []
    def body():
        m.stamp(st0)
        torch.mm(x, w.t(), out_dtype=torch.float32, out=o)
        rcs.append(m.launch_probe(o, expect, ts, bad, mode, G))
    body(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            body()
    except Exception as ex:
        print(f"mode {mode}: capture failed: {ex}"); continue
    torch.cuda.synchronize()
    starts, waits, tot = [], [], []
    for r in range(20):
        o.zero_(); bad.zero_(); flush.sum(); torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        t = ts.view(G, 2).cpu() - st0.cpu()
        starts.append(t[:, 0].min().item() / 1e3); waits.append(t[:, 1].min().item() / 1e3)
        tot.append(a.elapsed_time(b) * 1e3)
        assert bad.item() == 0, f"mode {mode}: {bad.item()} wrong GEMM values seen after the wait"
    print(f"mode {mode} (rc {rcs[-1]}): probe first block start {statistics.median(starts):6.1f} us, first wait return "
          f"{statistics.median(waits):6.1f} us after the stamp kernel; graph {statistics.median(tot):6.1f} us; data OK", flush=True)
