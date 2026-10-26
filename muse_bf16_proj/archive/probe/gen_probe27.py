# probe27 (check run): wq timelines + ablations on the judge GPU. kernel_fn falls back to cuBLAS (CANDS cleared).
# Prints per spec: graph time vs cuBLAS and per-CTA timeline (first W / loop end / reduced / end, min/med/max).
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
subprocess.run(['python3', root + 'src/mk.py', 'src/sub40d9_tmpl.py', 'probe/_p27base.py'], check=True, cwd=root)
s = open(root + 'probe/_p27base.py').read()
s = s.replace('load_inline("muse_proj_v40"', 'load_inline("muse_probe27"')
wq_src = ('#define WQ_LIST(X) X(32, 1, 2, 16, 8, 2, 1) X(128, 2, 2, 9, 5, 2, 1) X(32, 1, 2, 16, 8, 2, 2) X(32, 1, 1, 16, 8, 2, 2) '
          'X(16, 1, 3, 20, 8, 2, 2) X(16, 1, 2, 16, 8, 2, 2) X(32, 1, 3, 20, 8, 2, 2)\n'
          '#define WQ_ABL_LIST(X) X(32, 1, 2, 16, 8, 256, 2, 1) X(32, 1, 2, 16, 8, 10, 2, 1) X(32, 1, 2, 16, 8, 5, 2, 1) '
          'X(128, 2, 2, 9, 5, 5, 2, 1) X(128, 2, 2, 9, 5, 10, 2, 1) X(128, 2, 2, 9, 5, 256, 2, 1) '
          'X(32, 1, 2, 16, 8, 10, 2, 2) X(32, 1, 2, 16, 8, 5, 2, 2)\n' + open(root + 'src/wq.cu').read())
plan_src = open(root + 'scratch/plan_wq.py').read()
SPECS = sys.argv[1].split(',') if len(sys.argv) > 1 else []
probe = r'''

WQ_CUDA = r"""@@WQ@@"""
@@PLAN@@

def _probe27(dev, weights):
    import time, statistics
    t_start = time.time()
    ext = load_inline("wq_probe27", cpp_sources="void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl);",
                      cuda_sources=WQ_CUDA, functions=["wq_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-DWQ_ABL"], extra_ldflags=["-lcuda"], verbose=False)
    print("P27 GPU", torch.cuda.get_device_name(dev), f"compiled {time.time() - t_start:.0f}s", flush=True)
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    def tg(gs, reps=15):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    z = torch.zeros(1, device=dev); gfix = _graph(lambda: z.add_(1))
    nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
    dbg = torch.zeros(8 * 4096, dtype=torch.int64, device=dev)
    keep, cache = [], {}
    for spec_ in @@SPECS@@:
        if time.time() - t_start > 240:
            print("P27 budget exhausted", flush=True); break
        pr = spec_.split(':')
        layer, m, NT, NWG, CL, WS, XS = pr[0], int(pr[1]), int(pr[2]), int(pr[3]), int(pr[4]), int(pr[5]), int(pr[6])
        abl = int(pr[7]) if len(pr) > 7 else 0
        dp = int(pr[8]) if len(pr) > 8 else 2
        kq = int(pr[9]) if len(pr) > 9 else 1
        w = weights[layer].contiguous(); n, K = w.shape
        if layer not in cache: cache[layer] = compress_nat(w)
        cn = cache[layer]
        S, KB = cn["S"], cn["KB"]
        un = wg_units(cn["units"], NWG)
        esc = plan_wq(S, KB, NWG, CL, cn["rows"], cn["cols"], cn["hb"], nat_lane_elem, kq).to(dev)
        x = torch.randn((m, K), device=dev).to(torch.bfloat16)
        o = torch.empty((m, n), dtype=torch.bfloat16, device=dev); keep += [o, esc, un, x]
        code = abl | (dp << 16) | (kq << 20)
        f = (lambda d, un=un, x=x, o=o, esc=esc, NT=NT, NWG=NWG, CL=CL, WS=WS, XS=XS, code=code: ext.wq_run(un, x, o, esc, KB, cn["base"], NT, NWG, CL, WS, XS, d, code))
        try:
            f(nodbg); torch.cuda.synchronize()
        except Exception as e:
            print("P27", spec_, "failed", str(e)[:100], flush=True); continue
        refo = x.double() @ w.double().t()
        err = float((o.double() - refo).norm() / refo.norm())
        G = (n // (64 * NWG)) * CL * ((m + NT - 1) // NT)
        runs = []
        for rep in range(5):
            dbg.zero_(); FL.sum(); torch.cuda.synchronize()
            f(dbg); torch.cuda.synchronize()
            d = dbg.view(-1, 8)[:G, :8].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        ob = torch.empty((m, n), dtype=torch.bfloat16, device=dev); keep.append(ob)
        ts = tg([_graph(lambda f=f: f(nodbg)), _graph(lambda x=x, w=w, ob=ob: torch.mm(x, w.t(), out=ob)), gfix])
        def col(k):
            v = d[:, k]; v = v[(v > -1e3) & (v < 1e3)]
            if v.numel() == 0: return "-"
            return f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"
        print(f"P27 {spec_} G={G} err={err:.1e} t={ts[0] - ts[2]:.2f} cublas={ts[1] - ts[2]:.2f} | first {col(1)} | loopend {col(2)} | red {col(3)} | end {col(4)}", flush=True)
    print(f"P27 done {time.time() - t_start:.0f}s", flush=True)

'''
probe = probe.replace('@@WQ@@', wq_src).replace('@@PLAN@@', plan_src.replace('import torch\n', '')).replace('@@SPECS@@', repr(SPECS))
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
s = s.replace('    _get_ext()\n    # autotune', '    _probe27(dev, weights)\n    CANDS.clear()\n    # autotune', 1)
assert '_probe27(dev, weights)' in s
open(root + 'probe/probe27.py', 'w').write(s)
print('wrote probe/probe27.py', len(s))
