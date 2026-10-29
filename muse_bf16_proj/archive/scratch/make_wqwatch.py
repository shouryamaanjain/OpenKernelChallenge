# H200 W / x stream timelines of wq (src/wq_body.cu -DWQ_WATCH): after tuning, every wq candidate is replayed after an L2
# flush (median of 9 runs); per-CTA stamps: start / loop end / end (WQ_TS) and per k-block W ready, W chunk issued
# (producer), x ready (WQ_WS). Prints medians over CTAs at a few k-blocks + the mid-stream slope (us per k-block).
# usage: GEN=<generator> ... python3 scratch/make_wqwatch.py <spec.py>   (spec: NAME, CANDS)
import subprocess, sys, runpy, os
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
spec = runpy.run_path(sys.argv[1])
name = spec['NAME']
subprocess.run(['python3', root + 'scratch/make_sweep.py', sys.argv[1]], check=True, cwd=root, env=os.environ)
p = root + f'probe/sw_{name}.py'
s = open(p).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)
rep('"-DRD_ESR=16", "-DRRC_POST"]', '"-DRD_ESR=16", "-DRRC_POST", "-DWQ_WATCH"]')
tl = r'''
_WT = []
import atexit as _atexit
_atexit.register(lambda: print("\n".join(["[WT-END]"] + _WT), flush=True))


def _wq_watch(st, weights):
    ext = _get_ext()
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(99)
    dbg = torch.zeros(16384 + 512 * 256, dtype=torch.int64, device=dev)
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
        gs = ch[12] if len(ch) > 12 else 0
        er = ch[13] if len(ch) > 13 else 0
        wsrc_ = st[f"{layer}_wqri_{ch[2]}_{ch[3]}_{ch[7]}"] if ri else st[f"{layer}_wqu{ch[2]}" + (f"_so{ch[3]}" if so else "") + (f"_g{gs}" if gs else "")]
        def f(ch=ch, x=x, out=out, wsrc_=wsrc_, so=so, ri=ri, gs=gs, er=er, layer=layer):
            ext.wq_run(wsrc_, x, out, st["plans"][(layer, ch)], st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], ch[4], ch[5], dbg,
                       ((ch[6] % 20) << 16) | (ch[7] << 20) | (so << 24) | ((ch[6] // 20) << 25) | ((ch[9] if len(ch) > 9 else 0) << 28) | (ri << 32) | (gs << 33) | (er << 35) | (ch[10] if len(ch) > 10 else 0))
        g = _graph(f)
        runs = []
        for r in range(9):
            dbg.zero_(); _FL.sum(); torch.cuda.synchronize()
            g.replay(); torch.cuda.synchronize()
            d = dbg.cpu()
            ts = d[:16384].view(-1, 8)
            G = int((ts[:, 0] > 0).sum())
            t0 = ts[:G, 0].min()
            w = d[16384:16384 + G * 256].view(G, 256)
            rel = lambda v: torch.where(v > 0, (v - t0).double() / 1e3, torch.full(v.shape, float("nan"), dtype=torch.float64))
            runs.append((rel(ts[:G, :5]), rel(w)))
        def med(sel):
            vals = [torch.nanmedian(sel(dd, ww)).item() for dd, ww in runs]
            vals.sort()
            return vals[len(vals) // 2]
        KBc = None
        for j in range(63, -1, -1):
            if not torch.isnan(runs[0][1][:, j]).all():
                KBc = j + 1; break
        idx = [j for j in (0, 1, 2, 4, 8, 16, 32, 48, 63) if KBc and j < KBc] + ([KBc - 1] if KBc else [])
        line = (f"[WT] {layer} m={b} {ch}: start {med(lambda d, w: d[:, 0]):.2f} loop {med(lambda d, w: d[:, 2]):.2f} "
                f"end {med(lambda d, w: d[:, 4]):.2f} | end max {max(float(d[:, 4][~torch.isnan(d[:, 4])].max()) for d, _ in runs):.2f}")
        _WT.append(line); print(line, flush=True)
        ends = torch.stack([d[:, 4] for d, _ in runs])          # [runs, G]
        qs = torch.tensor([0.1, 0.5, 0.75, 0.9, 0.97, 1.0], dtype=torch.float64)
        dq = torch.stack([torch.quantile(e[~torch.isnan(e)], qs) for e in ends]).median(dim=0).values
        rank = ends.argsort(dim=1, descending=True)[:, :6]       # the 6 slowest CTAs of every run
        cnt = torch.bincount(rank.flatten(), minlength=ends.shape[1])
        top = torch.argsort(cnt, descending=True)[:8]
        line = ("[WT]   end p10/50/75/90/97/max " + "/".join(f"{float(v):.2f}" for v in dq) +
                " | slowest CTAs (times in top-6 of 9 runs): " + " ".join(f"{int(c)}x{int(cnt[c])}" for c in top if cnt[c] > 0))
        _WT.append(line); print(line, flush=True)
        lastw = torch.stack([w[:, KBc - 1] if KBc else w[:, 0] for _, w in runs])
        lq = torch.stack([torch.quantile(e[~torch.isnan(e)], qs) for e in lastw]).median(dim=0).values
        line = "[WT]   last W ready p10/50/75/90/97/max " + "/".join(f"{float(v):.2f}" for v in lq)
        _WT.append(line); print(line, flush=True)
        for nm, off in (("Wrdy", 0), ("Wiss", 64), ("xrdy", 128)):
            parts = []
            for j in sorted(set(idx)):
                v = med(lambda d, w, j=j: w[:, off + j])
                if v == v: parts.append(f"{j}:{v:.2f}")
            line = f"[WT]   {nm} " + " ".join(parts)
            _WT.append(line); print(line, flush=True)


'''
k0 = s.index('def kernel_fn(')
s = s[:k0] + tl + s[k0:]
rep('''        del gs, outs
    return st''', '''        del gs, outs
    try:
        _wq_watch(st, weights)
    except Exception as e:
        _WT.append(f"[WT] failed {str(e)[:300]}"); print(_WT[-1], flush=True)
    return st''')
open(p, 'w').write(s)
print("wq watch probe", p)
