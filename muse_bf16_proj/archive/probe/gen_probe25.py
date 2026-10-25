# probe25 (check run): exhaustive cuBLASLt config search on the judge GPU for the m=128/256 shapes (no autotune of our
# kernels: kernel_fn falls back to cuBLAS / hi+lo router). Prints the best configs per shape as rows to pin.
import subprocess
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
subprocess.run(['python3', root + 'src/mk.py', 'src/sub37_tmpl.py', 'probe/_p25base.py'], check=True, cwd=root)
s = open(root + 'probe/_p25base.py').read()
s = s.replace('load_inline("muse_proj_v37"', 'load_inline("muse_probe25"')
lts_src = open(root + 'src/lts.cu').read()
srch = open(root + 'scratch/ltsearch.py').read()
probe = r'''

LTS_CUDA = r"""@@LTS@@"""

def _probe25(dev, weights):
    import time, statistics
    t_start = time.time()
    CPP = """torch::Tensor lts_enum(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t clusters);
torch::Tensor lts_expand(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, torch::Tensor cfgs);
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
int64_t lts_version();"""
    ext = load_inline("lts_probe25", cpp_sources=CPP, cuda_sources=LTS_CUDA,
                      functions=["lts_enum", "lts_expand", "lts_run", "lts_version"], extra_cuda_cflags=["-O3"],
                      extra_ldflags=["-lcublasLt"], verbose=False)
    print("P25 GPU", torch.cuda.get_device_name(dev), "cublasLt", ext.lts_version(), f"compiled {time.time() - t_start:.0f}s", flush=True)
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    WS = 32 << 20
    ws = torch.empty(WS, dtype=torch.uint8, device=dev)
    def tg(gs, reps=11):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    def eager_times(fns, reps=2):
        ev = [[] for _ in fns]
        for r in range(reps):
            for i, f in enumerate(fns):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); f(); b.record(); ev[i].append((a, b))
            torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    z = torch.zeros(1, device=dev); gfix = _graph(lambda: z.add_(1))
    keep = []
    for layer, m in (("pooler", 256), ("qkv_gate", 256), ("pooler", 128), ("unpooler", 256), ("unpooler", 128),
                     ("o", 256), ("o", 128), ("qkv_gate", 128)):
        if time.time() - t_start > 200:
            print("P25 budget exhausted before", layer, m, flush=True); break
        w = weights[layer]; n, k = w.shape
        wt = w.t().contiguous()
        x = torch.randn((m, k), device=dev).to(torch.bfloat16)
        refo = (x.double() @ w.double().t())
        ob = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        gcub = _graph(lambda: torch.mm(x, w.t(), out=ob))
        keep += [wt, x, ob]
        res = []
        t0 = time.time()
        for L in (0, 1, 3):
            cands = ext.lts_enum(m, n, k, L, WS, 1)
            o = torch.empty((m, n), dtype=torch.bfloat16, device=dev); keep.append(o)
            wl = wt if L & 1 else w
            ok = []
            for c in cands:
                f = (lambda c=c, o=o, wl=wl, L=L: ext.lts_run(x, wl, o, c, ws, L))
                try:
                    if f() == 0: ok.append((c, f))
                except Exception:
                    pass
            torch.cuda.synchronize()
            ts = eager_times([f for _, f in ok])
            best = sorted(zip(ts, range(len(ok))))[:5]
            exp = ext.lts_expand(m, n, k, L, WS, torch.stack([ok[i][0] for _, i in best])) if best else []
            eok = []
            for c in exp:
                f = (lambda c=c, o=o, wl=wl, L=L: ext.lts_run(x, wl, o, c, ws, L))
                try:
                    if f() == 0: eok.append((c, f))
                except Exception:
                    pass
            torch.cuda.synchronize()
            ets = eager_times([f for _, f in eok])
            res += [(t, L, c) for t, (c, f) in zip(ts, ok)] + [(t, L, c) for t, (c, f) in zip(ets, eok)]
        res.sort(key=lambda r: r[0])
        top = res[:10]
        gs, outs = [], []
        for t, L, c in top:
            o = torch.empty((m, n), dtype=torch.bfloat16, device=dev); outs.append(o)
            wl = wt if L & 1 else w
            gs.append(_graph(lambda c=c, o=o, wl=wl, L=L: ext.lts_run(x, wl, o, c, ws, L)))
        keep += outs
        tt = tg(gs + [gcub, gfix])
        fix = tt[-1]
        order = sorted(range(len(top)), key=lambda i: tt[i])
        lines = []
        for i in order[:4]:
            t, L, c = top[i]
            err = float((outs[i].double() - refo).norm() / refo.norm())
            lines.append(f"{tt[i] - fix:.2f} L{L} {c.tolist()} e{err:.0e}")
        print(f"P25 {layer} m={m}: cuBLAS {tt[-2] - fix:.2f} | " + " | ".join(lines) + f" | {time.time() - t0:.0f}s", flush=True)
        del gs
    print(f"P25 done {time.time() - t_start:.0f}s", flush=True)

'''
probe = probe.replace('@@LTS@@', lts_src)
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
# no autotune, no main extension: kernel_fn falls back to cuBLAS / hi+lo router
s = s.replace('    _get_ext()\n    # autotune', '    _probe25(dev, weights)\n    CANDS.clear()\n    # autotune', 1)
assert '_probe25(dev, weights)' in s
open(root + 'probe/probe25.py', 'w').write(s)
print('wrote probe/probe25.py', len(s))
