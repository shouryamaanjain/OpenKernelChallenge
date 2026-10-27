# H200 timeline probe: a sweep probe (scratch/make_sweep.py) built with RD_TL, which after tuning replays every rd pick
# after an L2 flush and prints per-CTA globaltimer stamps (0 start, 1 first ST group done, 2 loop end, 3 partials in
# shared memory, 4 end) as percentiles over CTAs (median of 9 runs), split by how many CTAs share the SM.
# usage: python3 scratch/make_tl.py <spec.py>   (spec defines NAME and CANDS, rd candidates only) -> probe/sw_<NAME>.py
import subprocess, sys, runpy, os
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
spec = runpy.run_path(sys.argv[1])
name = spec['NAME']
env = dict(os.environ, GEN=os.environ.get("GEN", "make_v79.py"))
subprocess.run(['python3', root + 'scratch/make_sweep.py', sys.argv[1]], check=True, cwd=root, env=env)
p = root + f'probe/sw_{name}.py'
s = open(p).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)
rep('"-DRD_ESR=16"', '"-DRD_ESR=16", "-DRD_TL"' + (', "-DRD_TL2"' if os.environ.get("TL2") else ''))
rep('"rtws_run", "rrz_run"]', '"rtws_run", "rrz_run", "rd_tl_get", "rd_tl_zero"]')
# declarations + the zero helper (rd_tl_get is defined in rd.cu under RD_TL)
k = s.index('CPP_SRC = """') + len('CPP_SRC = """')
s = s[:k] + '\ntorch::Tensor rd_tl_get(int64_t n);\nvoid rd_tl_zero();\n' + s[k:]
k = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
j = s.index('"""', k)
s = s[:j] + '\nvoid rd_tl_zero() { void* p_; cudaGetSymbolAddress(&p_, rd::rd_tl); cudaMemset(p_, 0, sizeof(rd::rd_tl)); }\n' + s[j:]
tl = r'''
def _timelines(st, weights):
    ext = _get_ext()
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(99)
    for (layer, b), cl in CANDS.items():
      for ch in cl:
        if ch[0] != "rd":
            continue
        K = weights[layer].shape[1]
        n = 1024 if (layer == "unpooler" and b <= 8) else weights[layer].shape[0]
        x = torch.randn((b, K), generator=gen, device=dev).to(torch.bfloat16)
        out = torch.empty((b, n), dtype=torch.bfloat16, device=dev)
        g = _graph(lambda: _run(st, layer, ch, x, out))
        runs = []
        for r in range(9):
            ext.rd_tl_zero(); _FL.sum(); torch.cuda.synchronize()
            g.replay(); torch.cuda.synchronize()
            d = ext.rd_tl_get(16384).view(-1, 8)
            d = d[d[:, 0] > 0]
            t0 = d[:, 0].min()
            dd = (d[:, [0, 1, 2, 3, 4, 6, 7]] - t0).double() / 1e3
            dd[:, 5:] = d[:, 6:8].double()   # TL2: clock64 cycles (sum, stores)
            dd[d[:, [0, 1, 2, 3, 4, 6, 7]] == 0] = float("nan")
            runs.append((dd, d[:, 5]))
        G = runs[0][0].shape[0]
        sm = runs[0][1]
        per = torch.bincount(sm, minlength=200)[sm]
        def pct(k, mask=None):
            vals = []
            for dd, _ in runs:
                v = dd[:, k] if mask is None else dd[mask, k]
                v = v[~torch.isnan(v)]
                if v.numel() == 0: return "-"
                vals.append(torch.quantile(v, torch.tensor([0.0, 0.5, 0.9, 1.0], dtype=torch.float64)))
            q = torch.stack(vals).median(dim=0).values
            return "/".join(f"{float(a):.2f}" for a in q)
        line = f"[TL] {layer} m={b} {ch} G={G}: start {pct(0)} | first {pct(1)} | loop {pct(2)} | red {pct(3)} | sum {pct(5)} | st {pct(6)} | end {pct(4)}"
        _TL.append(line); print(line, flush=True)
        for c in sorted(set(per.tolist())):
            msk = per == c
            line = f"[TL]    {int(msk.sum())} CTAs on SMs holding {c}: first {pct(1, msk)} | loop {pct(2, msk)} | end {pct(4, msk)}"
            _TL.append(line); print(line, flush=True)


'''
k0 = s.index('def kernel_fn(')
s = s[:k0] + tl + s[k0:]
rep('''        del gs, outs
    return st''', '''        del gs, outs
    try:
        _timelines(st, weights)
    except Exception as e:
        _TL.append(f"[TL] failed {str(e)[:200]}"); print(_TL[-1], flush=True)
    return st''')
open(p, 'w').write(s)
print("timeline probe", p)
