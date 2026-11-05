import torch, statistics, sys
sys.path.insert(0, "/work/muse_attention_decode/scratch")
from gbig_src import GBIG_SRC
from torch.utils.cpp_extension import load_inline
m = load_inline("gbig_t4", cpp_sources="void run(torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, int64_t chunk, int64_t ctas_per_req, int64_t depth, int64_t occ, torch::Tensor sink);\nvoid run_empty(torch::Tensor x, torch::Tensor a, int64_t g, int64_t t, int64_t c, int64_t mode);",
                cuda_sources=GBIG_SRC, functions=["run", "run_empty"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
dev = "cuda"
flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)
x = torch.zeros(4, device=dev); a = torch.zeros(1 << 20, dtype=torch.int32, device=dev)
def graph(fn):
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
xb = torch.zeros(1, device=dev)
gb = graph(lambda: xb.add_(1))
cfgs = [(1, 32, 0, 0), (16, 128, 0, 0), (16, 128, 16, 0), (16, 128, 8, 0), (224, 128, 16, 0), (224, 128, 0, 0), (132, 512, 0, 0), (120, 512, 4, 0), (28, 512, 14, 0),
        (16, 128, 0, 1), (16, 128, 16, 1)]
gs = [graph(lambda c=c: m.run_empty(x, a, *c)) for c in cfgs]
ts = [[] for _ in gs]; tb = []
for rep in range(60):
    for k, g in enumerate(gs + [gb]):
        flush.sum()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        (ts[k] if k < len(gs) else tb).append(e0.elapsed_time(e1) * 1e3)
base = statistics.median(tb)
print(f"base graph (x.add_) {base:.2f} us")
for c, t in zip(cfgs, ts):
    print(f"grid {c[0]:4d} block {c[1]:4d} cluster {c[2]:2d} {'1 load' if c[3] else 'empty '}: {statistics.median(t) - base:6.2f} us over base")
