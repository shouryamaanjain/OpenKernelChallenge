"""Module LOAD-ORDER test for D1K (copy of tools/mkd1ab.py): the lab runs inside prepare() BEFORE the production D1K
module is loaded, builds/loads the tags' modules in the order given (tag 'prod' = the production flags), and reports
every tag against the FIRST loaded one (does the first-loaded module instance run faster, independent of its code?).
Variants: tag=-DX,... (the flags appended to _D1K_FLAGS); 'prod=' (empty) = production flags. Timed on judge-like bs-1 routings
(fresh routing per repetition, cold L2 before every graph replay, rotation order, the replay fixed cost subtracted).
Every variant and the production build share the same weights (no placement noise between them). Prints per
local-expert-count medians and the median paired ratio prod / variant (> 1: the variant is faster), plus a
correctness check of every variant against the production output. kernel_fn is unchanged.
usage: python tools/mkd1ab.py base.py out.py tag=-DX,-DY [tag2=...] [--reps N]   (local: D1AB_GRID=80 for H200 emulation)"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("out")
ap.add_argument("var", nargs="+")
ap.add_argument("--reps", type=int, default=300)
ap.add_argument("--rev", default="")
a = ap.parse_args()
variants = []
for v in a.var:
    tag, fl = v.split("=", 1)
    variants.append((tag, [f for f in fl.split(",") if f]))
full = open(a.base).read()
old = '''    st = {"own": own, "ext": _X_prepare(weights)}
    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)
    torch.cuda.synchronize()
    return st
'''
assert full.count(old) == 1, "prepare pattern not found"
new = '''    st = {"own": own, "ext": _X_prepare(weights)}
    torch.cuda.synchronize()
    try:
        _d1ab(st)  # (before the production D1K module is loaded: the lab sets the load order)
    except Exception as ex:  # diagnostics only
        print("d1ab failed:", repr(ex)[:400], flush=True)
    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)
    torch.cuda.synchronize()
    return st
'''
full = full.replace(old, new)
lab = r'''

# ======================================== D1K paired A/B lab (inside prepare, untimed) ========================================
_D1AB_VARIANTS = @VARIANTS@
_D1AB_REPS = @REPS@
_D1AB_REV = @REV@


def _d1ab_inputs(seed, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((1, 4096), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((1, 256), generator=gen, device=device)
    z = torch.randn((256,), generator=gen, device=device)
    u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32).contiguous(),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float().contiguous(),
            "config": {"local_start": 0, "local_count": 32}}


def _d1ab(state):
    import statistics, time
    own = state["own"]
    dev = own["w1"].device
    _g = int(__import__("os").environ.get("D1AB_GRID", "0") or 0)  # local H200 emulation (fewer SMs); never set on the judge
    if _g:
        own = dict(own)
        own["grid"] = _g
        print(f"d1ab: grid override {_g}", flush=True)
    tags = [t for t, _ in _D1AB_VARIANTS]  # load order = the order given; the FIRST tag is the reference
    mods = {}
    for t, f in _D1AB_VARIANTS:
        mods[t] = _d1k_module(list(_D1K_FLAGS) + list(f))
        print(f"d1ab: loaded {t} (order {len(mods)})", flush=True)
    # per-buffer allocation order: buffers listed in _D1AB_REV are allocated for the tags in REVERSE order (the
    # others in tag order), each buffer type in its own pass
    def _mk(name):
        if name == "inter" or name == "zbuf":
            return torch.full((2 * 8, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
        if name == "ssp":
            return torch.full((2 * 8 * 256,), -1, dtype=torch.int32, device=dev).view(torch.float32)
        if name == "ctrl":
            return torch.zeros((64,), dtype=torch.int32, device=dev)
        return torch.zeros((132 * 32,), dtype=torch.int64, device=dev)
    sts = {t: {} for t in tags}
    for name in ("ctrl", "inter", "zbuf", "ssp", "trace"):
        for t in (list(reversed(tags)) if name in _D1AB_REV else tags):
            sts[t][name] = _mk(name)
    print(f"d1ab: reversed buffers {_D1AB_REV}", flush=True)
    d0 = _d1ab_inputs(1, dev)
    sx, sid, stw = d0["hidden_states"].clone(), d0["topk_ids"].clone(), d0["topk_weights"].clone()
    sdata = {"hidden_states": sx, "topk_ids": sid, "topk_weights": stw, "config": d0["config"]}
    outs, graphs = {}, {}
    for t in tags:
        outs[t] = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
        _d1k_run(mods[t], sdata, own, sts[t], outs[t])
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _d1k_run(mods[t], sdata, own, sts[t], outs[t])
        graphs[t] = g
    flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
    xz = torch.zeros(1, device=dev)
    ge = torch.cuda.CUDAGraph()
    with torch.cuda.graph(ge):
        xz.add_(1)
    fc = []
    for _ in range(100):
        flush.sum()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); ge.replay(); e1.record()
        torch.cuda.synchronize()
        fc.append(e0.elapsed_time(e1) * 1e3)
    fcm = statistics.median(fc)
    res = {t: {} for t in tags}
    bad = {t: 0 for t in tags}
    t_start = time.time()
    i = 0
    for i in range(_D1AB_REPS):
        if time.time() - t_start > 120:
            break
        d = _d1ab_inputs(60000 + i, dev)
        sx.copy_(d["hidden_states"]); sid.copy_(d["topk_ids"]); stw.copy_(d["topk_weights"])
        E = int(((d["topk_ids"] >= 0) & (d["topk_ids"] < 32)).sum())
        order = tags[i % len(tags):] + tags[:i % len(tags)]
        for t in order:
            flush.sum()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); graphs[t].replay(); e1.record()
            torch.cuda.synchronize()
            res[t].setdefault(E, []).append(e0.elapsed_time(e1) * 1e3 - fcm)
        if i % 25 == 0:
            ref = outs[tags[0]].float()
            for t in tags[1:]:
                err = ((outs[t].float() - ref).norm() / ref.norm().clamp(min=1e-12)).item()
                if not err < 1e-2:
                    bad[t] += 1
    print(f"d1ab fixed {fcm:.2f} us, reps {i + 1}, mismatches vs {tags[0]} {bad}", flush=True)
    r0 = tags[0]
    for E in sorted(res[r0]):
        p = statistics.median(res[r0][E])
        parts = [f"{r0} {p:6.2f}"]
        for t in tags[1:]:
            v = statistics.median(res[t][E])
            pr = [res[r0][E][j] / res[t][E][j] for j in range(len(res[t][E]))]
            parts.append(f"{t} {v:6.2f} (x{statistics.median(pr):.3f})")
        print(f"d1ab E={E} n {len(res[r0][E]):3d}: " + " | ".join(parts), flush=True)
    for t in tags[1:]:
        allp = [res[r0][E][j] / res[t][E][j] for E in res[t] for j in range(len(res[t][E]))]
        print(f"d1ab {t}: median paired ratio {r0}/{t} over all reps {statistics.median(allp):.4f}", flush=True)
'''.replace("@VARIANTS@", repr(variants)).replace("@REPS@", str(a.reps)).replace("@REV@", repr(a.rev.split(",") if a.rev else []))
k = full.index("\ndef prepare(weights):")
full = full[:k] + lab + "\n" + full[k:]
open(a.out, "w").write(full)
print("wrote", a.out, "variants", [t for t, _ in variants])
