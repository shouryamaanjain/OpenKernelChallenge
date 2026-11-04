import os, sys, torch, time
sys.path.insert(0, os.path.dirname(__file__))
from ov_src import SRC, CPP, PK
from torch.utils.cpp_extension import load_inline
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
wg = load_inline("ov_local_v1", cpp_sources=CPP, cuda_sources=SRC, functions=["cdr_set", "wgemm", "h2p_pred"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
ns = {"torch": torch}; exec(PK, ns)
dev = torch.device("cuda"); g = torch.Generator(device=dev).manual_seed(99)
zb = torch.empty(0, device=dev); N, K = 8192, 1024
Ws = [(torch.randn((N, K), generator=g, device=dev) / 32.0).to(torch.bfloat16) for _ in range(4)]
Wt = [ns["_pack_tiles"](W.contiguous()) for W in Ws]
def bench(cfgs, rounds=7, npg=12, reps=8):
    graphs = {}
    s = torch.cuda.Stream()
    for name, call, nc in cfgs:
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for c in range(nc): call(c)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for r in range(npg): call(r % nc)
        graphs[name] = gr
    tm = {k: [] for k in graphs}
    for r in range(rounds):
        for k, gr in graphs.items():
            gr.replay(); torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(reps): gr.replay()
            e1.record(); torch.cuda.synchronize()
            tm[k].append(e0.elapsed_time(e1) * 1000 / (reps * npg))
    return {k: sorted(v)[len(v) // 2] for k, v in tm.items()}
for T in (8, 16, 32):
    x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16); xs = x.clone()
    a = torch.zeros((T, N), device=dev)
    pw = (10 | ((4 | 128) << 8) | (132 << 24) | (1 << 23)) if T <= 8 else (6 | (1 << 23))
    res = {}
    for carve in (-1, 100):
        for PL in (0.3, 4.0, 8.0):
            def f(c, PL=PL, carve=carve):
                a.zero_(); wg.cdr_set(5); wg.h2p_pred(xs, x, PL, carve)
                wg.wgemm(Wt[c], x, a, a, N, N, 1, zb, pw)
            def pz(c, PL=PL, carve=carve):
                a.zero_(); wg.h2p_pred(xs, x, PL, carve)
            tm = bench([("o", f, 4), ("pz", pz, 4)])
            res[(carve, PL)] = tm["o"] - tm["pz"]
    print(f"T={T}: " + "  ".join(f"carve {c} pred {p}: {v:.2f}" for (c, p), v in res.items()), flush=True)
