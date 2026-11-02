# dyn probe driver (local H100 or inside an H200 check): static vs dynamic tail claiming, graph replays after a 256 MB
# read flush, median; prints graph-relative us minus a trivial graph
import torch, statistics, sys
from torch.utils.cpp_extension import load_inline
def run(src_path, tag="[dyn]"):
    src = open(src_path).read()
    ext = load_inline("dyn_probe_v1", cpp_sources="int64_t dyn_run(torch::Tensor w, torch::Tensor out, torch::Tensor acc64, torch::Tensor ctl, int64_t ctas, int64_t nw, int64_t mode, int64_t t, int64_t alu, int64_t ku);",
                      cuda_sources=src, functions=["dyn_run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
    W = torch.randint(0, 255, (64 << 20,), dtype=torch.uint8, device='cuda')
    FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
    def graph(fn):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s): fn(); fn()
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        torch.cuda.synchronize(); return g
    def tg(gs, reps=151):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
    lines = []
    for (name, ctas, nw) in (("qkv28MB", 144, 16), ("pool50MB", 128, 32)):
        G = ctas * nw
        cfgs = [(0, 1), (1, 1), (1, 2)]
        gs, keep = [], []
        for (mode, t) in cfgs:
            out = torch.zeros(G * 32, dtype=torch.int32, device='cuda')
            acc = torch.zeros(G * 32, dtype=torch.int64, device='cuda')
            ctl = torch.zeros(2, dtype=torch.int32, device='cuda')
            keep.append((out, acc, ctl))
            assert ext.dyn_run(W, out, acc, ctl, ctas, nw, mode, t, 10, 8) == 0
            torch.cuda.synchronize()
            gs.append(graph(lambda mode=mode, t=t, out=out, acc=acc, ctl=ctl: ext.dyn_run(W, out, acc, ctl, ctas, nw, mode, t, 10, 8)))
        ts = tg(gs + [gfix])
        ok = all(int(k[2][0].item()) == 0 and int(k[2][1].item()) == 0 for k in keep[1:])
        lines.append(f"{tag} {name} " + ' '.join(f"{'static' if mode == 0 else f'dynT{t}'}:{tm - ts[-1]:.2f}" for (mode, t), tm in zip(cfgs, ts[:-1])) + f" ctl_reset_ok {ok}")
    return lines
if __name__ == "__main__":
    for l in run('/work/muse_bf16_proj/scratch/runs31/dyn_probe.cu'): print(l, flush=True)
