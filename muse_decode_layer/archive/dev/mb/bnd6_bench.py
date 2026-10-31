"""bnd5 (layer) vs bnd6 (register-only rows) at T = 128 / 256, graph replays, cold L2 (read flush), the branch row just
written by a preceding copy (in L2, as after the GEMM). usage: python dev/mb/bnd6_bench.py layer.py"""
import os, sys, importlib.util, fcntl, statistics
import torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/muse_decode_layer")
src = open("/work/muse_decode_layer/dev/mb/bnd6.cu").read() + r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void bnd6(torch::Tensor b, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
          torch::Tensor s_out, torch::Tensor h_out, int64_t nt) {
  const int T = s.size(0), nb = b.size(1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T); cfg.blockDim = dim3((unsigned)nt); cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  if (nt == 512) cudaLaunchKernelEx(&cfg, bnd6_kernel<512, true>, (const void*)b.data_ptr(), nb, (const float*)nullptr, s.data_ptr<float>(),
      alpha.data_ptr<float>(), beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(), 1e-8f, 1e-5f);
  else cudaLaunchKernelEx(&cfg, bnd6_kernel<1024, true>, (const void*)b.data_ptr(), nb, (const float*)nullptr, s.data_ptr<float>(),
      alpha.data_ptr<float>(), beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(), 1e-8f, 1e-5f);
}
'''
m6 = load_inline("bnd6_bench_v1", cpp_sources="void bnd6(torch::Tensor b, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, int64_t nt);",
                 cuda_sources=src, functions=["bnd6"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
ext = L._load()
dev = "cuda"
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
for T in (128, 256):
    g = torch.Generator(device=dev).manual_seed(1)
    bsrc = torch.randn((T, 8192), generator=g, device=dev).to(torch.bfloat16)
    b = torch.empty_like(bsrc)
    s = torch.randn((T, 8192), generator=g, device=dev)
    al, be, gn = (torch.rand(8192, generator=g, device=dev) + 0.5 for _ in range(3))
    so5, ho5 = torch.empty((T, 8192), device=dev), torch.empty((T, 8192), device=dev, dtype=torch.bfloat16)
    so6, ho6 = torch.empty_like(so5), torch.empty_like(ho5)
    zb = torch.zeros(4, device=dev)
    def r5():
        b.copy_(bsrc); ext.bnd5(b, b, 0, s, al, be, gn, so5, ho5, 1e-8, 1e-5, zb[:0], 1 | 2)
    def r6(nt):
        b.copy_(bsrc); m6.bnd6(b, s, al, be, gn, so6, ho6, nt)
    fns = {"bnd5": r5, "bnd6_512": lambda: r6(512), "bnd6_1024": lambda: r6(1024)}
    graphs = {}
    for k, f in fns.items():
        f(); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            f()
        graphs[k] = gr
    # copy-only baseline
    gc = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gc):
        b.copy_(bsrc)
    graphs["copy"] = gc
    times = {k: [] for k in graphs}
    for rep in range(200):
        for k, gr in graphs.items():
            flush.sum()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); gr.replay(); e1.record(); torch.cuda.synchronize()
            times[k].append(e0.elapsed_time(e1) * 1e3)
    graphs["bnd5"].replay(); graphs["bnd6_512"].replay(); torch.cuda.synchronize()
    d_s = ((so5 - so6).norm() / so5.norm()).item(); d_h = ((ho5.float() - ho6.float()).norm() / ho5.float().norm()).item()
    print(f"T={T}: " + "  ".join(f"{k} {statistics.median(v):.2f}" for k, v in times.items()) + f"  | diff s {d_s:.2e} h {d_h:.2e}", flush=True)
