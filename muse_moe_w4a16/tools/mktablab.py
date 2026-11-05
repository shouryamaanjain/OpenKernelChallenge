"""H200 lab for the external kernel's stream-K cost tables (needs an RTCOST build in _X_MAIN_DEFINES: tools/patch_rtcost.py):
one compiled module, many table variants; each variant's graph captures its own launch parameters (okc_set_costs per
batch bucket before the capture). Timing as mkxlab (cold-L2 flush before every replay, variants alternating, per-rep
event sync), printed per seed + totals; the production tables are restored afterwards.
usage: python tools/mktablab.py in.py out.py   (variants / seeds: edit _TLAB_VARIANTS / _TLAB_SEEDS in the output)"""
import sys
src = open(sys.argv[1]).read()
assert "-DOKC_RTCOST=1" in src and "okc_set_costs" in src
lab = r'''

# ======================================== cost-table lab (timing only, inside prepare) ========================================
_TLAB_A0 = (112, 135, 140, 158, 173, 185, 200, 207)
_TLAB_B0 = (100, 104, 115, 123, 132, 144, 156, 174)
_TLAB_VARIANTS = []   # (tag, tableA or None, tableB or None): None = production
_TLAB_SEEDS = []


def _tlab_pack(t):
    v = 0
    for i, c in enumerate(t):
        v |= (int(c) & 255) << (8 * i)
    return v - (1 << 64) if v >= (1 << 63) else v


def _tlab_bucket(M):
    return 0 if M <= 48 else 1 if M <= 96 else 2 if M <= 192 else 3


def _tlab_inputs(bs, seed, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bs, 4096), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=device)
    z = torch.randn((256,), generator=gen, device=device)
    u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32).contiguous(),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float().contiguous()}


_tlab_orig_prepare = prepare


def prepare(weights):
    import time, statistics
    state = _tlab_orig_prepare(weights)
    est = state["ext"]
    sfx = est.get("sfx", ())
    ext = _X__ext(tuple(_X__main_defines(sfx)) + tuple(sfx))  # the production module (its PRMTSC suffix included)
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    rt = globals().get("_X_RTCOSTS", {})
    def prod(b):  # this bucket's production tables (tuned per bucket via _X_RTCOSTS, else the compiled ones)
        ta, tb = rt.get(b, (_TLAB_A0, _TLAB_B0))
        return _tlab_pack(ta), _tlab_pack(tb)
    tot = {}
    try:
        for bs, seed in _TLAB_SEEDS:
            d = _tlab_inputs(bs, seed)
            b = _tlab_bucket(bs)
            graphs, ref = {}, None
            for tag, ta, tb in [("base", None, None)] + list(_TLAB_VARIANTS):
                pa0, pb0 = prod(b)
                ext.okc_set_costs(b, _tlab_pack(ta) if ta else pa0, _tlab_pack(tb) if tb else pb0)
                out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
                def fn(out=out):
                    ext.okc_run(est["w"], est["scratch"], d["hidden_states"], d["topk_ids"], d["topk_weights"], out,
                                est["lo"], est["cnt"], est["grid"])
                for _ in range(2):
                    fn()
                    torch.cuda.synchronize()
                if ref is None:
                    ref = out.float().clone()
                err = float((out.float() - ref).norm() / ref.norm().clamp(min=1e-12))
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn()
                graphs[tag] = (g, err, out)  # (keep the graph's output buffer alive)
            ext.okc_set_costs(b, *prod(b))
            tags = list(graphs)
            times = {t: [] for t in tags}
            ev_a, ev_b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for rep in range(40):
                for t in (tags if rep % 2 == 0 else tags[::-1]):
                    flush.sum()
                    ev_a.record(); graphs[t][0].replay(); ev_b.record()
                    ev_b.synchronize()
                    times[t].append(ev_a.elapsed_time(ev_b) * 1e3)
            med = {t: statistics.median(v) for t, v in times.items()}
            for t in tags:
                tot.setdefault(t, 0.0)
                tot[t] += med[t]
            print(f"tlab bs={bs:3d} s{seed}: " + " | ".join(f"{t} {med[t]:7.1f}" + (f" (err {graphs[t][1]:.1e})" if graphs[t][1] > 1e-3 else "")
                                                       for t in tags), flush=True)
            del graphs
        print("tlab total: " + " | ".join(f"{t} {tot[t]:8.1f} ({100 * (tot[t] / tot['base'] - 1):+.2f}%)" for t in tot), flush=True)
    finally:
        for b in range(4):
            ext.okc_set_costs(b, *prod(b))
    return state
'''
open(sys.argv[2], "w").write(src + lab)
print("wrote", sys.argv[2])
