# H200 timeline probe for wq (runtime globaltimer stamps through wq_run's dbg tensor: 0 start, 1 first K phase step,
# 2 loop end (every wgmma retired), 3 epilogue pushes done, 4 end, 5 SM id): a sweep probe (scratch/make_sweep.py)
# that after tuning replays every wq candidate after an L2 flush and prints per-CTA stamp percentiles (median of 9
# runs), split by how many CTAs share the SM, re-printed at exit.
# usage: GEN=<generator> python3 scratch/make_wqtl.py <spec.py>   (spec: NAME, CANDS) -> probe/sw_<NAME>.py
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
tl = r'''
_WT = []
import atexit as _atexit
_atexit.register(lambda: print("\n".join(["[WT-END]"] + _WT), flush=True))


def _wq_timelines(st, weights):
    ext = _get_ext()
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(99)
    dbg = torch.zeros(1 << 16, dtype=torch.int64, device=dev)
    for (layer, b), cl in CANDS.items():
      for ch in cl:
        if ch[0] != "wq" or (layer, ch) not in st["plans"]:
            continue
        K = weights[layer].shape[1]
        n = weights[layer].shape[0]
        x = torch.randn((b, K), generator=gen, device=dev).to(torch.bfloat16)
        out = torch.empty((b, n), dtype=torch.bfloat16, device=dev)
        so = ch[8] if len(ch) > 8 else 0
        ri = ch[11] if len(ch) > 11 else 0
        wsrc_ = st[f"{layer}_wqri_{ch[2]}_{ch[3]}_{ch[7]}"] if ri else st[f"{layer}_wqu{ch[2]}" + (f"_so{ch[3]}" if so else "")]
        def f(ch=ch, x=x, out=out, wsrc_=wsrc_, so=so, ri=ri, layer=layer):
            ext.wq_run(wsrc_, x, out, st["plans"][(layer, ch)], st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], ch[4], ch[5], dbg,
                       ((ch[6] % 20) << 16) | (ch[7] << 20) | (so << 24) | ((ch[6] // 20) << 25) | ((ch[9] if len(ch) > 9 else 0) << 28) | (ri << 32))
        g = _graph(f)
        runs = []
        for r in range(9):
            dbg.zero_(); _FL.sum(); torch.cuda.synchronize()
            g.replay(); torch.cuda.synchronize()
            d = dbg.view(-1, 8).cpu()
            d = d[d[:, 0] > 0]
            t0 = d[:, 0].min()
            dd = (d[:, 0:5] - t0).double() / 1e3
            dd[d[:, 0:5] == 0] = float("nan")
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
        line = f"[WT] {layer} m={b} {ch} G={G}: start {pct(0)} | step1 {pct(1)} | loop {pct(2)} | push {pct(3)} | end {pct(4)}"
        _WT.append(line); print(line, flush=True)
        for c in sorted(set(per.tolist())):
            msk = per == c
            line = f"[WT]    {int(msk.sum())} CTAs on SMs holding {c}: step1 {pct(1, msk)} | loop {pct(2, msk)} | end {pct(4, msk)}"
            _WT.append(line); print(line, flush=True)


'''
k0 = s.index('def kernel_fn(')
s = s[:k0] + tl + s[k0:]
rep('''        del gs, outs
    return st''', '''        del gs, outs
    try:
        _wq_timelines(st, weights)
    except Exception as e:
        _WT.append(f"[WT] failed {str(e)[:200]}"); print(_WT[-1], flush=True)
    return st''')
open(p, 'w').write(s)
print("wq timeline probe", p)
