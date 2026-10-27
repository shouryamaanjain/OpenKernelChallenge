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
rep('"-DRD_ESR=16"', '"-DRD_ESR=16", "-DRD_TL"' + (', "-DRD_TL2"' if os.environ.get("TL2") else '') + (', "-DRD_TL3"' if os.environ.get("TL3") else ''))
rep('"rtws_run", "rrz_run"', '"rtws_run", "rrz_run", "rd_tl_get", "rd_tl_zero"')
# declarations + the zero helper (rd_tl_get is defined in rd.cu under RD_TL)
k = s.index('CPP_SRC = """') + len('CPP_SRC = """')
s = s[:k] + '\ntorch::Tensor rd_tl_get(int64_t n);\nvoid rd_tl_zero();\n' + s[k:]
k = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
j = s.index('"""', k)
s = s[:j] + '\nvoid rd_tl_zero() { void* p_; cudaGetSymbolAddress(&p_, rd::rd_tl); cudaMemset(p_, 0, sizeof(rd::rd_tl)); }\n' + s[j:]
tl = r'''
TL3_ = @@TL3@@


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
            if TL3_:
                dd[:, 5] = (d[:, 6] - t0).double() / 1e3   # TL3: loop end before the VE pass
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
        # is the tail systematic? per-SM latest loop end in each run, correlated across runs; slowest SM ids
        try:
            vecs = []
            for dd, smr in runs:
                v = torch.full((200,), float("nan"), dtype=torch.float64)
                le = dd[:, 2].clone(); le[torch.isnan(le)] = -1.0
                v.scatter_reduce_(0, smr.long().cpu(), le.cpu(), reduce="amax", include_self=False)
                vecs.append(v)
            V_ = torch.stack(vecs)
            ok = ~torch.isnan(V_).any(dim=0)
            V_ = V_[:, ok]
            ids = torch.nonzero(ok).flatten()
            Z = (V_ - V_.mean(dim=1, keepdim=True)) / V_.std(dim=1, keepdim=True).clamp(min=1e-9)
            C = (Z @ Z.T) / (V_.shape[1] - 1)
            nr = C.shape[0]
            mc = float((C.sum() - C.diagonal().sum()) / (nr * (nr - 1)))
            slow = [ids[torch.argsort(V_[r], descending=True)[:8]].tolist() for r in range(3)]
            mean_rank = V_.mean(dim=0)
            top = ids[torch.argsort(mean_rank, descending=True)[:12]].tolist()
            line = f"[TL]    SM tail corr {mc:.2f} (mean pairwise, {nr} runs); slowest SMs run0 {slow[0]} run1 {slow[1]} run2 {slow[2]}; by mean {top}"
            _TL.append(line); print(line, flush=True)
            spread = (V_.max(dim=1).values - V_.median(dim=1).values).median()
            line = f"[TL]    per-SM loop end: max - median {float(spread):.2f} us; SM mean loop end sorted (us) " + " ".join(f"{float(a):.2f}" for a in torch.sort(mean_rank).values[::11])
            _TL.append(line); print(line, flush=True)
        except Exception as e:
            _TL.append(f"[TL]    smcorr failed {str(e)[:120]}"); print(_TL[-1], flush=True)


'''
tl = tl.replace('@@TL3@@', 'True' if os.environ.get("TL3") else 'False')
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
