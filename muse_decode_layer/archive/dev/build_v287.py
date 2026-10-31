# v287 = v274 + on-device cuBLASLt search in prepare() for the T = 128 / 256 GEMMs (knob _LT_SEARCH, default 1; budget
# _LT_BUDGET s): the pinned candidates were all found on the local H100, where these GEMMs run near its DRAM bound; on the
# H200 the T = 128 pooler (72 CTAs, per-SM L2-bound) and others may prefer split-K / wide tiles. Per GEMM: lts_enum on 4
# layouts, eager-time, expand the best 8 per layout (split-K / swizzle / custom / cluster), then graph-time the best 16 +
# the pinned candidates against cuBLAS (cold L2, alternating) and keep the fastest exact config.
# usage: python build_v287.py sub_v274r.py sub_v287.py
import re, sys
SRC, DST = sys.argv[1:3]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:200])
    s = s.replace(old, new)


rep('''int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
int64_t lc_edge(int64_t arm);''', '''int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
torch::Tensor lts_enum(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t clusters, int64_t odt);
torch::Tensor lts_expand(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, torch::Tensor cfgs, int64_t odt);
int64_t lc_edge(int64_t arm);''')
rep('''"bnd5", "lts_run", "lc_edge", "wgemmz", "bnd4z"],''', '''"bnd5", "lts_run", "lts_enum", "lts_expand", "lc_edge", "wgemmz", "bnd4z"],''')

rep('''def _lt_tune(st, dev):''', '''_LT_SEARCH = int(os.environ.get("MUSE_LT_SEARCH", "1"))     # v287: on-device cuBLASLt search in prepare (T = 128 / 256 GEMMs)
_LT_BUDGET = float(os.environ.get("MUSE_LT_BUDGET", "90"))   # v287: seconds for the whole search
_LT_ORDER = [("pr", 128), ("unp", 128), ("pr", 256), ("unp", 256), ("qkv", 128), ("qkv", 256), ("o", 128), ("o", 256)]


def _lt_search_cands(ext, nm, T, st, dev, t_end, flush):
    """eager-ranked configs of the full cuBLASLt space for (nm, T) on this device: [(layout, cfg tensor)]"""
    import statistics, time
    w = st[_LT_W[nm]]
    N, K = w.shape
    odt = 0 if _LT_ODT[nm] == torch.bfloat16 else 1
    x = torch.randn((T, K), device=dev).to(torch.bfloat16)
    refo = x.double() @ w.double().t()
    tol = 1e-2 if odt == 0 else 1e-4
    WS = st["lt_ws"].numel()
    res = []

    def etimes(fns, reps=3):
        ev = [[] for _ in fns]
        for r in range(reps):
            for i, f in enumerate(fns):
                flush.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); f(); b.record(); ev[i].append((a, b))
            torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) for a, b in e) for e in ev]

    for L in (0, 1, 2, 3):
        if time.time() > t_end:
            break
        wl = st[_LT_W[nm] + "_T"] if L & 1 else w
        o = torch.empty((T, N), dtype=_LT_ODT[nm], device=dev)
        try:
            cands = ext.lts_enum(T, N, K, L, WS, 1, odt)
        except Exception:
            continue
        ok = []
        for c in cands:
            try:
                if ext.lts_run(x, wl, o, c, st["lt_ws"], L) == 0:
                    ok.append(c)
            except Exception:
                pass
        torch.cuda.synchronize()
        if not ok:
            continue
        ts = etimes([(lambda c=c: ext.lts_run(x, wl, o, c, st["lt_ws"], L)) for c in ok])
        best = [ok[i] for _, i in sorted(zip(ts, range(len(ok))))[:8]]
        for t_, i in sorted(zip(ts, range(len(ok))))[:8]:
            res.append((t_, L, ok[i]))
        if time.time() > t_end:
            continue
        try:
            exp = ext.lts_expand(T, N, K, L, WS, torch.stack(best), odt)
        except Exception:
            continue
        eok = []
        for c in exp:
            try:
                if ext.lts_run(x, wl, o, c, st["lt_ws"], L) != 0:
                    continue
                torch.cuda.synchronize()
                if float((o.double() - refo).norm() / refo.norm()) < tol:
                    eok.append(c)
            except Exception:
                pass
        if eok:
            ets = etimes([(lambda c=c: ext.lts_run(x, wl, o, c, st["lt_ws"], L)) for c in eok])
            res += [(t_, L, c) for t_, c in zip(ets, eok)]
    res.sort(key=lambda r: r[0])
    out, seen = [], set()
    for t_, L, c in res:   # the 16 fastest (eager), then the 4 fastest split-K configs (the H200 may rank them differently)
        key = (L, tuple(int(v) for v in c.tolist()))
        if key in seen:
            continue
        seen.add(key)
        out.append((L, c.to(torch.int64).cpu()))
        if len(out) >= 16:
            break
    nsk = 0
    for t_, L, c in res:
        if int(c[2]) <= 1:
            continue
        key = (L, tuple(int(v) for v in c.tolist()))
        if key in seen:
            continue
        seen.add(key)
        out.append((L, c.to(torch.int64).cpu()))
        nsk += 1
        if nsk >= 4:
            break
    return out


def _lt_tune(st, dev):''')

# in _lt_tune: candidates = pinned (+ searched when _LT_SEARCH)
rep('''    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)   # read flush (as the judge): no dirty lines
    import statistics
    for (nm, T), cands in _LT_CANDS.items():
        if nm not in _LT_SET:
            continue''', '''    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)   # read flush (as the judge): no dirty lines
    import statistics, time as _time
    t_end = _time.time() + _LT_BUDGET
    items = [(k, _LT_CANDS.get(k, [])) for k in _LT_ORDER] + [(k, v) for k, v in _LT_CANDS.items() if k not in _LT_ORDER]
    for (nm, T), cands in items:
        if nm not in _LT_SET:
            continue
        searched = []
        if _LT_SEARCH and _time.time() < t_end:
            try:
                searched = _lt_search_cands(ext, nm, T, st, dev, t_end, flush)
            except Exception as e_:
                print(f"lt search {nm} T={T}: {type(e_).__name__}: {str(e_)[:80]}", flush=True)
                searched = []''')
rep('''        for ch in [None] + [(L, torch.tensor(list(c) + [0], dtype=torch.int64)) for L, c in cands]:''',
    '''        pinned = [(L, torch.tensor(list(c) + [0], dtype=torch.int64)) for L, c in cands]
        pin_keys = {(L, tuple(int(v) for v in c.tolist())) for L, c in pinned}
        extra = [(L, c) for L, c in searched if (L, tuple(int(v) for v in c.tolist())) not in pin_keys]
        for ch in [None] + pinned + extra:''')
rep('''        print(f"lt {nm} T={T}: cuBLAS {med[0] * 1e3:.1f} us, chosen {'cuBLAS' if chs[best] is None else chs[best][0]} {med[best] * 1e3:.1f} us", flush=True)''',
    '''        nsk = sum(1 for c in chs[1:] if c is not None and int(c[1][2]) > 1)
        sk_t = [m_ for m_, c in zip(med[1:], chs[1:]) if c is not None and int(c[1][2]) > 1]
        print(f"lt {nm} T={T}: cuBLAS {med[0] * 1e3:.1f} us, chosen {'cuBLAS' if chs[best] is None else chs[best][0]} {med[best] * 1e3:.1f} us"
              + ("" if chs[best] is None else f" cfg {[int(v) for v in chs[best][1].tolist()]}") + f" ({len(chs) - 1} cands, {nsk} split-K, best split-K {min(sk_t) * 1e3 if sk_t else -1:.1f} us; t {_time.time() - t_end + _LT_BUDGET:.0f} s)", flush=True)''')
s = re.sub(r'"muse_layer_v274(_attn|_px|_m8)?"', lambda mo: f'"muse_layer_v287{mo.group(1) or ""}"', s)
s = s.replace('load_inline("muse_layer_v268_moe"', 'load_inline("muse_layer_v287_moe"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
