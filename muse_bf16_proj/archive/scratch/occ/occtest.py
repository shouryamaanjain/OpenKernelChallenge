import os, torch
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
from torch.utils.cpp_extension import load_inline
src = "#include <torch/extension.h>\n#include <vector>\n" + open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "occ.cu")).read()
m = load_inline("occ_test2", cpp_sources="std::vector<int64_t> occ_info(int64_t threads, int64_t smem);", cuda_sources=src, functions=["occ_info"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
for thr, sm in ((384, 200 << 10), (640, 180 << 10), (288, 220 << 10)):
    v = m.occ_info(thr, sm)
    print(torch.cuda.get_device_name(), f"{thr} thr {sm >> 10} KB:", " ".join(f"{i + 1}:{n}" for i, n in enumerate(v)))
