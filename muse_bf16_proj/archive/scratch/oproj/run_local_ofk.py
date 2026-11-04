import os, sys, torch, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ov_src import SRC, CPP, PK
from torch.utils.cpp_extension import load_inline
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
OFK = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ofk.cu")).read()
LAY = open("/work/muse_decode_layer/sub_final56.py").read()
_a = LAY.index("DEV void tma_3d(uint32_t dst"); _b = LAY.index("template <int TN, int S, bool MS = false, bool XU = false, int XM = 0>", _a)
src = SRC + "\n" + LAY[_a:_b] + "\n" + OFK
cpp = CPP + "void ofk(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap);\n"
wg = load_inline("ofk_local_v2", cpp_sources=cpp, cuda_sources=src, functions=["cdr_set", "wgemm", "h2p_pred", "ofk"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
ns = {"torch": torch}; exec(PK, ns)
dev = torch.device("cuda"); g = torch.Generator(device=dev).manual_seed(99)
zb = torch.empty(0, device=dev); N, K = 8192, 1024
Ws = [(torch.randn((N, K), generator=g, device=dev) / 32.0).to(torch.bfloat16) for _ in range(4)]
Wt = [ns["_pack_tiles"](W.contiguous()) for W in Ws]
bad = 0
for T in (1, 2, 5, 8, 9, 15, 16, 17, 31, 32):
    x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16)
    for pc in (0, 2, 4, 7, 15):
        a = torch.full((T, N), float("nan"), device=dev)
        wg.ofk(Wt[1], x, a, zb, pc); torch.cuda.synchronize()
        ref = x.float() @ Ws[1].float().t()
        e = ((a - ref).norm() / ref.norm()).item()
        if not (e < 1e-5): bad += 1
        if pc == 0: print(f"T={T} pcap={pc} relerr {e:.2e}", flush=True)
print("bad", bad, flush=True)
if bad: sys.exit(1)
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
for T in (1, 8, 16, 32):
    x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16); xs = x.clone()
    a = torch.zeros((T, N), device=dev)
    if T == 1:
        pw = 10 | ((2 | 128) << 8) | (116 << 24) | (1 << 23)
    elif T <= 8:
        pw = 10 | ((4 | 128) << 8) | (132 << 24) | (1 << 23)
    else:
        pw = 6 | (1 << 23)
    line = []
    for PL in (0.3, 4.0, 8.0):
        def fb(c, PL=PL):
            a.zero_(); wg.cdr_set(5); wg.h2p_pred(xs, x, PL, 100)
            wg.wgemm(Wt[c], x, a, a, N, N, 1, zb, pw)
        def fo(c, PL=PL):
            a.zero_(); wg.h2p_pred(xs, x, PL, 100)
            wg.ofk(Wt[c], x, a, zb, 0)
        def fo2(c, PL=PL):
            a.zero_(); wg.h2p_pred(xs, x, PL, 100)
            wg.ofk(Wt[c], x, a, zb, 4 if T == 1 else 8)
        def pz(c, PL=PL):
            a.zero_(); wg.h2p_pred(xs, x, PL, 100)
        tm = bench([("base", fb, 4), ("ofk", fo, 4), ("ofk_p4", fo2, 4), ("pz", pz, 4)])
        line.append(f"pred {PL}: base {tm['base'] - tm['pz']:.2f} ofk {tm['ofk'] - tm['pz']:.2f} ofk_p4 {tm['ofk_p4'] - tm['pz']:.2f}")
    print(f"T={T}: " + " | ".join(line), flush=True)
