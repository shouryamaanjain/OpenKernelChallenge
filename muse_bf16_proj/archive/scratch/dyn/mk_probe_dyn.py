# Build scratch/dyn/probe_dyn.py = sub_v113vee2 + an H200 A/B of the toy rd-like GEMV (scratch/dyn/dyn.cu): static
# per-warp K ranges vs dynamic intra-CTA unit claiming vs the bare stream, pooler / qkv / o shapes ([dyn] lines).
src = open('scratch/runs31/sub_v113vee2.py').read()
src = src.replace('load_inline("muse_proj_v113vee2"', 'load_inline("muse_proj_dynp1"', 1)
assert 'muse_proj_dynp1' in src
DYN_CU = open('scratch/dyn/dyn.cu').read()
HOOK = r'''
DYN_CU = r"""''' + DYN_CU + r'''"""


def _dyn_probe(weights):
    """[dyn] H200 diagnostic: judge-style time (cold L2, graph replay, minus a trivial graph) of a toy m=1 GEMV on
    random 12-bit-sized weights: bare stream vs static per-warp K ranges vs dynamic intra-CTA unit claiming."""
    import statistics
    ext = load_inline("muse_dyn_probe1", cpp_sources="void dyn_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t ST, int64_t MODE);",
                      cuda_sources=DYN_CU, functions=["dyn_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    dev = weights["qkv_gate"].device
    fl = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    def graph(fn):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn(); fn()
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        return g
    def tg(gs, reps):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                fl.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record()
                ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    z = torch.zeros(1, device=dev)
    VAR = [(16, 1, 2), (16, 1, 0), (16, 1, 1), (16, 2, 0), (16, 2, 1), (8, 2, 0), (8, 2, 1), (32, 1, 0), (32, 1, 1)]
    names = {0: "static", 1: "dynamic", 2: "stream"}
    for name, (N, K) in {"pooler": (4096, 8192), "qkv": (2304, 8192), "o": (8192, 1024)}.items():
        w = torch.randint(0, 255, (N * K * 3 // 2,), dtype=torch.uint8, device=dev)
        x = torch.randn(K, device=dev).to(torch.bfloat16)
        out = torch.empty(N, device=dev, dtype=torch.bfloat16)
        vs = [v for v in VAR if (K // 64) % v[0] == 0]
        gs = [graph(lambda v=v: ext.dyn_run(w, x, out, v[0], v[1], v[2])) for v in vs] + [graph(lambda: z.add_(1))]
        tg(gs, 5)
        res = [tg(gs, 41) for _ in range(5)]
        tf = statistics.median(r[-1] for r in res)
        rows = sorted(((statistics.median(r[i] - tf for r in res), min(r[i] - tf for r in res), max(r[i] - tf for r in res), v) for i, v in enumerate(vs)))
        print(f"[dyn] {name} N={N} K={K}: trivial {tf:.2f} us", flush=True)
        for t, lo, hi, v in rows:
            print(f"[dyn]   {t:6.2f} [{lo:5.2f} .. {hi:5.2f}]  {names[v[2]]} NW{v[0]} ST{v[1]}", flush=True)
        del gs, w

'''
i = src.index('\ndef prepare(')
src = src[:i] + '\n' + HOOK + src[i:]
old = '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
'''
assert src.count(old) == 1
src = src.replace(old, '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _dyn_probe(weights)
    except Exception as _e:
        print(f"[dyn] failed: {str(_e)[:200]}", flush=True)
    return st
''')
open('scratch/dyn/probe_dyn.py', 'w').write(src)
print(len(src))
