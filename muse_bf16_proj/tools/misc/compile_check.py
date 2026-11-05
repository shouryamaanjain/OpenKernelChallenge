# compile-only check of src/rd.cu and src/wq.cu with the submission flags (and with the layer hooks defined)
import os, sys, time
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
root = '/work/muse_bf16_proj/src/'
for tag, pre in (("plain", ""), ("hooks", '#define LAYER_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")\n#define LAYER_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")\n')):
    t0 = time.time()
    load_inline("cc_rd_" + tag, cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);",
                cuda_sources=pre + open(root + 'rd.cu').read(), functions=["rd_run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_SMALLM", "-DRD_ER4", "-DRD_ESR=16", "-DD9_LAYOUT"], verbose=False)
    load_inline("cc_wq_" + tag, cpp_sources="void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl);",
                cuda_sources=pre + open(root + 'wq.cu').read(), functions=["wq_run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"], extra_ldflags=["-lcuda"], verbose=False)
    print(tag, "compiled", f"{time.time() - t0:.0f}s", flush=True)
