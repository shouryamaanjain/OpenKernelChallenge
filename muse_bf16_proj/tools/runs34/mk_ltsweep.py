# probe_lt = <src> + a [diag] hook: an H200 sweep of every legal cuBLASLt config (lts_enum: heuristics + all algo ids x
# tiles x stages x cluster shapes; lts_expand on the best: FP32-reduced split-K, swizzle, custom option, cluster) for the
# four cuBLAS-picked shapes (pooler m=128 / 256, unpooler m=256, qkv m=256), layouts 0 / 1, timed like the tuner (cold
# L2 graph replays). Prints the top configs with their ("lt", layout, cfg) tuples and the current pin's time in the same
# run. CHECK probe only (diagnostic output; the scored path is unchanged).   python3 scratch/runs34/mk_ltsweep.py <src> <dst>
import re, sys
SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()
# export the enumeration functions
old = "int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);"
assert s.count(old) == 1
s = s.replace(old, old + "\ntorch::Tensor lts_enum(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t clusters);\n"
              "torch::Tensor lts_expand(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, torch::Tensor cfgs);")
old2 = 'functions=["dg_run", "lts_run",'
assert s.count(old2) == 1
s = s.replace(old2, 'functions=["dg_run", "lts_run", "lts_enum", "lts_expand",')
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1
s = s.replace(f'load_inline("{mods[0]}"', 'load_inline("muse_proj_ltsweep"')
HOOK = r'''

def _lt_sweep(st, weights):
    """[diag] lt: H200 sweep of cuBLASLt configs for the cuBLAS-picked shapes (tuner-style cold-L2 graph timing, us)."""
    import time as _t
    ext = _get_ext(); dev = weights["o"].device
    t_all = _t.time()
    ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
    for layer, m in (("pooler", 256), ("unpooler", 256), ("qkv_gate", 256), ("pooler", 128)):
        if _t.time() - t_all > 75:
            print(f"[diag] lt {layer} m={m}: skipped (time budget)", flush=True); continue
        w = weights[layer]; n, k = w.shape
        wt = w.t().contiguous()
        x = torch.randn(m, k, device=dev).to(torch.bfloat16)
        out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
        ref = (x.float() @ w.float().t())
        res = []
        for layout in (0, 1):
            try:
                cf = ext.lts_enum(m, n, k, layout, 32 << 20, 1)
            except Exception as e_:
                print(f"[diag] lt {layer} m={m} L{layout}: enum failed {str(e_)[:80]}", flush=True); continue
            rows = [tuple(int(v) for v in cf[i].tolist()) for i in range(cf.shape[0])][:600]
            wl = wt if layout & 1 else w
            gs, keep = [], []
            for r_ in rows:
                cfg = torch.tensor(list(r_[:9]) + [32 << 20], dtype=torch.int64)
                try:
                    if ext.lts_run(x, wl, out, cfg, ws, layout) != 0: continue
                    torch.cuda.synchronize()
                    if not bool(torch.allclose(out.float(), ref, rtol=2e-2, atol=2e-2)): continue
                    gs.append(_graph(lambda cfg=cfg, wl=wl, layout=layout: ext.lts_run(x, wl, out, cfg, ws, layout))); keep.append((layout, r_[:9]))
                except Exception:
                    continue
            if not gs: continue
            ts = _time(gs, reps=11)
            res += [(t, kk) for t, kk in zip(ts, keep)]
            del gs
        res.sort()
        top = res[:20]
        # refine + expand the best 6 configs per layout family
        exp = []
        for t, (layout, c9) in top[:6]:
            try:
                cf2 = ext.lts_expand(m, n, k, layout, 32 << 20, torch.tensor([list(c9) + [0]], dtype=torch.int64))
                exp += [(layout, tuple(int(v) for v in cf2[i].tolist())[:9]) for i in range(cf2.shape[0])]
            except Exception:
                pass
        cand = list(dict.fromkeys([kk for _, kk in top] + exp))[:120]
        pins = [c for c in CANDS.get((layer, m), []) if c[0] == "lt"]
        cand = list(dict.fromkeys([(c[1], tuple(c[2])) for c in pins] + cand))
        gs, keep = [], []
        for layout, c9 in cand:
            wl = wt if layout & 1 else w
            cfg = torch.tensor(list(c9) + [32 << 20], dtype=torch.int64)
            try:
                if ext.lts_run(x, wl, out, cfg, ws, layout) != 0: continue
                torch.cuda.synchronize()
                if not bool(torch.allclose(out.float(), ref, rtol=2e-2, atol=2e-2)): continue
                gs.append(_graph(lambda cfg=cfg, wl=wl, layout=layout: ext.lts_run(x, wl, out, cfg, ws, layout))); keep.append((layout, c9))
            except Exception:
                continue
        ts = _time(gs, reps=61) if gs else []
        best = sorted(zip(ts, keep))
        pin_t = {(c[1], tuple(c[2])): None for c in pins}
        for t, kk in zip(ts, keep):
            if kk in pin_t: pin_t[kk] = t
        print(f"[diag] lt {layer} m={m}: {len(res)} timed, {len(keep)} refined; pins " + " ".join(f"{kk}={v * 1e3:.2f}" for kk, v in pin_t.items() if v is not None), flush=True)
        for t, (layout, c9) in best[:8]:
            print(f"[diag] lt {layer} m={m}:   {t * 1e3:.2f}  ('lt', {layout}, {c9})", flush=True)
        del gs
    print(f"[diag] lt sweep total {_t.time() - t_all:.0f}s", flush=True)

'''
i = s.index('\ndef prepare(')
s = s[:i] + '\n' + HOOK + s[i:]
old3 = '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
'''
assert s.count(old3) == 1
s = s.replace(old3, '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _lt_sweep(st, weights)
    except Exception as _e:
        print(f"[diag] lt sweep failed: {str(_e)[:120]}", flush=True)
    return st
''')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()))
