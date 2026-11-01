# Is there an L1/shared-carveout switch cost inside the timed region? Time decode1 sliding (and d1f, v1s) graph replays after
# the judge-style flush (torch sum), with or without an extra untimed dummy kernel using large dynamic smem between them.
import sys, json, importlib.util, torch, statistics
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
src = r"""
#include <torch/extension.h>
__global__ void big(int* o) { extern __shared__ int sm[]; sm[threadIdx.x] = threadIdx.x; __syncthreads(); if (threadIdx.x == 0 && o) o[blockIdx.x] = sm[5]; }
void run(torch::Tensor o, int64_t smem, int64_t blocks) {
  cudaFuncSetAttribute(big, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  big<<<(int)blocks, 128, (size_t)smem>>>(o.data_ptr<int>());
}
"""
d = load_inline("carve1", cpp_sources="void run(torch::Tensor o, int64_t smem, int64_t blocks);", cuda_sources=src, functions=["run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
o = torch.zeros(1024, dtype=torch.int32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda"); gb = graph(lambda: x.add_(1))
for ci in [int(v) for v in sys.argv[2].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
    g = graph(lambda: m.kernel_fn(data))
    res = {}
    for mode in ("plain", "big200k", "big64k", "plain2", "big200k2"):
        ts, tb = [], []
        for r in range(60):
            for k in (0, 1):
                flush.sum()
                if mode.startswith("big200k"): d.run(o, 200 * 1024, 132)
                if mode.startswith("big64k"): d.run(o, 64 * 1024, 132)
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); (g if k == 0 else gb).replay(); b.record(); torch.cuda.synchronize()
                (ts if k == 0 else tb).append(a.elapsed_time(b) * 1e3)
        res[mode] = statistics.median(ts) - statistics.median(tb)
    print(cases[ci]["load"], cases[ci]["layer"], "  ".join(f"{k} {v:.2f}" for k, v in res.items()), flush=True)
