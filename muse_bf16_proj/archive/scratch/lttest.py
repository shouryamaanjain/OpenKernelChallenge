# Enumerate cuBLASLt algorithms for the scored GEMM shapes and time them (graph replay, cold L2) vs torch.mm.
import os, sys, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
src = open('/work/muse_bf16_proj/src/lt.cu').read()
ext = load_inline("lttest2", cpp_sources=src, functions=["lt_heuristics", "lt_run"], extra_cflags=["-O2"], extra_ldflags=["-lcublasLt"],
                  extra_include_paths=["/usr/local/cuda/include"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
wsb = torch.empty(64 << 20, dtype=torch.uint8, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(gs, reps=20):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
ms = [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "128,256").split(',')]
for name in ['pooler', 'qkv_gate', 'o', 'unpooler']:
    w = W[name]
    N, K = w.shape
    for m in ms:
        x = ref.generate_input(m, name, seed=5)['x']
        out = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
        algos = ext.lt_heuristics(m, N, K, K, 0, 32, 64 << 20)
        fns = [lambda: torch.mm(x, w.t())]
        names = ['torch']
        for i in range(algos.shape[0]):
            a = algos[i].clone()
            def f(a=a): ext.lt_run(x, w, out, a, wsb, 0.0)
            try:
                f(); torch.cuda.synchronize()
            except Exception as e:
                continue
            refo = x @ w.t()
            if (out.float() - refo.float()).abs().max() > 0.05:
                print('  bad algo', i); continue
            fns.append(f); names.append(f"a{i}")
        ts = tm([graph(f) for f in fns] + [gfix])
        res = sorted(zip([t - ts[-1] for t in ts[:-1]], names))
        print(f"{name} m={m}: torch {ts[0] - ts[-1]:.2f} | best: " + " | ".join(f"{n} {t:.2f}" for t, n in res[:5]) + f" | n_algos {algos.shape[0]}", flush=True)
