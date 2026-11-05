"""A-path placement lab (bs 8 / 16, our own kernel) for a v277-style hybrid file: after prepare(), K independent copies of
the A path's per-call state are allocated (inter / zbuf / prevr in copy order, ctrl in REVERSE copy order, or ctrl in
copy order with --ctrlfwd) and the production module is timed paired over them on judge-like routings (fresh routing
per repetition, cold L2 before every replay, rotation, the replay fixed cost subtracted). If timing follows the ctrl
order, the hot control line (per-expert phase counts C_CNT1 / C_CNT2, polled by every CTA's helper warp) is the
placement-sensitive part, like D1K's ssp (tools/patch_d1sspr.py). kernel_fn is unchanged.
usage: python tools/mkaord.py base.py out.py [--copies K] [--reps N] [--ctrlfwd]"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("out")
ap.add_argument("--copies", type=int, default=4)
ap.add_argument("--reps", type=int, default=200)
ap.add_argument("--ctrlfwd", action="store_true")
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
        _aord(st)
    except Exception as ex:  # diagnostics only
        print("aord failed:", repr(ex)[:400], flush=True)
    torch.cuda.synchronize()
    return st
'''
full = full.replace(old, new)
lab = r'''

# ======================================== A-path placement lab (inside prepare, untimed) ========================================
_AORD_K = @K@
_AORD_REPS = @REPS@
_AORD_CTRLFWD = @CTRLFWD@


def _aord_inputs(bs, seed, device="cuda"):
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
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float().contiguous(),
            "config": {"local_start": 0, "local_count": 32}}


def _aord(state):
    import statistics, time
    own = state["own"]
    dev = own["w1"].device
    K = _AORD_K
    copies = [{} for _ in range(K)]
    for k in range(K):  # the big sentinel buffers in copy order
        copies[k]["inter"] = torch.full((2 * (MAX_M * 8 + 1), 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
        copies[k]["zbuf"] = torch.full((2 * (MAX_M * 8 + 1), 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
        copies[k]["prevr"] = torch.full((2 * MAX_M * 8,), LOCAL, dtype=torch.uint8, device=dev)
    for k in (range(K) if _AORD_CTRLFWD else reversed(range(K))):  # the control counters
        copies[k]["ctrl"] = torch.zeros((1024,), dtype=torch.int32, device=dev)
    print(f"aord: {K} state copies, ctrl order {'forward' if _AORD_CTRLFWD else 'REVERSED'}", flush=True)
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
    for bs in (8, 16):
        mod = _module(bs)
        d0 = _aord_inputs(bs, 1, dev)
        sx, sid, stw = d0["hidden_states"].clone(), d0["topk_ids"].clone(), d0["topk_weights"].clone()
        outs, graphs = [], []
        for k in range(K):
            c = copies[k]
            out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
            fn = lambda c=c, out=out: mod.moe_forward(sx, sid, stw, 0, own["w1"], own["w2"], own["gs1"], own["gs2"], own["postw"],
                                                      c["inter"], c["zbuf"], out, c["ctrl"], own["xp"], own["ip"], c["prevr"],
                                                      own["grid"], RR)
            for _ in range(3):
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
        for i in range(_AORD_REPS):
            if time.time() - t_start > 150:
                break
            d = _aord_inputs(bs, 70000 + i, dev)
            sx.copy_(d["hidden_states"]); sid.copy_(d["topk_ids"]); stw.copy_(d["topk_weights"])
            order = list(range(K))[i % K:] + list(range(K))[:i % K]
            for k in order:
                flush.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); graphs[k].replay(); e1.record()
                torch.cuda.synchronize()
                res[k].append(e0.elapsed_time(e1) * 1e3 - fcm)
            if i % 25 == 0:
                ref = outs[0].float()
                for k in range(1, K):
                    err = ((outs[k].float() - ref).norm() / ref.norm().clamp(min=1e-12)).item()
                    if not err < 1e-2:
                        bad += 1
        n = len(res[0])
        parts = [f"c0 {statistics.median(res[0]):6.2f}"]
        for k in range(1, K):
            pr = [res[0][j] / res[k][j] for j in range(n)]
            parts.append(f"c{k} {statistics.median(res[k]):6.2f} (x{statistics.median(pr):.4f})")
        print(f"aord bs={bs:2d} reps {n} mismatches {bad}: " + " | ".join(parts), flush=True)
'''.replace("@K@", str(a.copies)).replace("@REPS@", str(a.reps)).replace("@CTRLFWD@", "True" if a.ctrlfwd else "False")
k = full.index("\ndef prepare(weights):")
full = full[:k] + lab + "\n" + full[k:]
open(a.out, "w").write(full)
compile(full, a.out, "exec")
print("wrote", a.out)
