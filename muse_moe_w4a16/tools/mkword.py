"""W-path placement lab for a v277-style hybrid file: after prepare(), K extra copies of the external kernel's per-call
scratch (_X__make_scratch: control counters / doneA / xready / ss / ybuf / stream-K fixups / doneAs / inter / xA / xB)
are allocated and the production MAIN module is timed paired over them on judge-like routings (fresh routing per
repetition, cold L2 before every replay, rotation, the replay fixed cost subtracted). A spread between identical code
on different scratch placements points at a placement-sensitive hot buffer (as D1K's ssp was). kernel_fn unchanged.
usage: python tools/mkword.py base.py out.py [--copies K] [--reps N]"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("out")
ap.add_argument("--copies", type=int, default=4)
ap.add_argument("--reps", type=int, default=60)
a = ap.parse_args()
full = open(a.base).read()
old = '''    st = {"own": own, "ext": _X_prepare(weights)}
    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)
    torch.cuda.synchronize()
    return st
'''
assert full.count(old) == 1, "prepare pattern not found"
new = '''    st = {"own": own, "ext": _X_prepare(weights)}
    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)
    torch.cuda.synchronize()
    try:
        _word(st)
    except Exception as ex:  # diagnostics only
        print("word failed:", repr(ex)[:400], flush=True)
    torch.cuda.synchronize()
    return st
'''
full = full.replace(old, new)
lab = r'''

# ======================================== W-path placement lab (inside prepare, untimed) ========================================
_WORD_K = @K@
_WORD_REPS = @REPS@


def _word_inputs(bs, seed, device="cuda"):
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


def _word(state):
    import statistics, time
    est = state["ext"]
    dev = est["w"][0].device if isinstance(est["w"], (list, tuple)) else torch.device("cuda")
    K = _WORD_K
    scs = [_X__make_scratch("cuda") for _ in range(K)]
    ext = _X__ext(tuple(_X__main_defines(est.get("sfx", ()))) + tuple(est.get("sfx", ())))
    flush = torch.ones(64 << 22, dtype=torch.float32, device="cuda")
    xz = torch.zeros(1, device="cuda")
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
    print(f"word: {K} scratch copies, fixed {fcm:.2f} us", flush=True)
    for bs in (128, 256):
        d0 = _word_inputs(bs, 1)
        sx, sid, stw = d0["hidden_states"].clone(), d0["topk_ids"].clone(), d0["topk_weights"].clone()
        outs, graphs = [], []
        for k in range(K):
            out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
            fn = lambda k=k, out=out: ext.okc_run(est["w"], scs[k], sx, sid, stw, out, est["lo"], est["cnt"], est["grid"])
            for _ in range(2):
                fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            outs.append(out)
            graphs.append(g)
        res = [[] for _ in range(K)]
        bad = 0
        t_start = time.time()
        for i in range(_WORD_REPS):
            if time.time() - t_start > 150:
                break
            d = _word_inputs(bs, 80000 + i)
            sx.copy_(d["hidden_states"]); sid.copy_(d["topk_ids"]); stw.copy_(d["topk_weights"])
            order = list(range(K))[i % K:] + list(range(K))[:i % K]
            for k in order:
                flush.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); graphs[k].replay(); e1.record()
                torch.cuda.synchronize()
                res[k].append(e0.elapsed_time(e1) * 1e3 - fcm)
            if i % 10 == 0:
                ref = outs[0].float()
                for k in range(1, K):
                    err = ((outs[k].float() - ref).norm() / ref.norm().clamp(min=1e-12)).item()
                    if not err < 1e-2:
                        bad += 1
        n = len(res[0])
        parts = [f"s0 {statistics.median(res[0]):7.2f}"]
        for k in range(1, K):
            pr = [res[0][j] / res[k][j] for j in range(n)]
            parts.append(f"s{k} {statistics.median(res[k]):7.2f} (x{statistics.median(pr):.4f})")
        print(f"word bs={bs:3d} reps {n} mismatches {bad}: " + " | ".join(parts), flush=True)
'''.replace("@K@", str(a.copies)).replace("@REPS@", str(a.reps))
k = full.index("\ndef prepare(weights):")
full = full[:k] + lab + "\n" + full[k:]
open(a.out, "w").write(full)
compile(full, a.out, "exec")
print("wrote", a.out)
