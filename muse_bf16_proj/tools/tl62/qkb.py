"""standalone qkv (T = 1 / 8) timing: current rd (144 CTAs x 16 warps) vs cluster split-K (576 x 4 warps, q16 packing).
cold = L2 flush before each replay (DRAM-bound on the H100), warm = no flush (28 MB of weights stay in L2: the H200-like
ALU-bound regime)."""
import sys, os, importlib.util, statistics as S
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
for T in (1, 8):
    x = (torch.randn(T, 8192, device="cuda") * 0.5).to(torch.bfloat16)
    outs, gs = [], []
    VARS = [("base", 0), ("CL", 1), ("CLown", 3)] if T == 1 else [("base", 0), ("CL", 5), ("CLown", 7)]
    for nm, q in VARS:
        L._QCL = q
        o = torch.zeros(T, 2304, device="cuda", dtype=torch.bfloat16)
        L._uk_qkv(st, x, o); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            L._uk_qkv(st, x, o)
        g.replay(); torch.cuda.synchronize()
        outs.append(o.clone()); gs.append(g)
    L._QCL = 0
    refo = (x.float() @ w["qkv_gate"].float().T) if "qkv_gate" in w else None
    for (nm, _), o in zip(VARS, outs):
        d = (o.float() - outs[0].float()).abs()
        r = "" if refo is None else " relerr-vs-fp32 %.3e" % ((o.float() - refo).norm() / refo.norm()).item()
        print(f"T{T} {nm}: max|diff vs base| {d.max().item():.3e} nonzero {int((d > 0).sum())}{r}", flush=True)
    for mode in ("cold", "warm"):
        ts = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                if mode == "cold": H.flush_l2()
                else: gs[i].replay()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ts[i].append((a, b))
        torch.cuda.synchronize()
        med = [S.median(a.elapsed_time(b) * 1e3 for a, b in t) for t in ts]
        print(f"T{T} {mode}: " + "  ".join(f"{nm} {m:6.2f}" for (nm, _), m in zip(VARS, med)), flush=True)
