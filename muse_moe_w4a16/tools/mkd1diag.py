"""H200 diagnostic lab for the bs-1 path (D1K) of a v277-style hybrid file: after prepare(), D1K is rebuilt with
-DD1_TRACE -DD1_WEND -DD1_EGPROF and run on judge-like bs-1 routings with 2 and 3 local experts (one warm run, then a
cold-L2 run per routing); per-CTA stamps are summarised: start (entry, first TMA, first data), phase-1 start, units
done, reducer (bpfull seen, epilogue done, red), combine (first poll issued, poll loop left, poll count, end), and
the end-game chain (last units-done CTA -> last reduction -> first / last combine end). kernel_fn is unchanged.
usage: python tools/mkd1diag.py base.py out.py [--reps N]"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("out")
ap.add_argument("--reps", type=int, default=3)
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
        _d1diag(st)
    except Exception as ex:  # diagnostics only
        print("d1diag failed:", repr(ex)[:400], flush=True)
    torch.cuda.synchronize()
    return st
'''
full = full.replace(old, new)
lab = r'''

# ======================================== D1K end-game diagnostics (inside prepare, untimed) ========================================
_D1DIAG_REPS = @REPS@


def _d1diag_inputs(seed, device="cuda"):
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


def _d1diag(state):
    own = state["own"]
    dev = own["w1"].device
    G = own["grid"]
    mod = _d1k_module(list(_D1K_FLAGS) + ["-DD1_TRACE", "-DD1_WEND", "-DD1_EGPROF"])
    st = _d1k_state(dev)
    flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
    q = lambda v: f"{v.min():.2f}/{v.median():.2f}/{v.max():.2f}" if len(v) else "-"
    for want in (2, 3):
        got = 0
        for i in range(2000):
            d = _d1diag_inputs(91000 + i, dev)
            if int(((d["topk_ids"] >= 0) & (d["topk_ids"] < 32)).sum()) != want:
                continue
            out = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
            _d1k_run(mod, d, own, st, out)
            torch.cuda.synchronize()
            st["trace"].zero_()
            flush.sum()
            torch.cuda.synchronize()
            _d1k_run(mod, d, own, st, out)
            torch.cuda.synchronize()
            t = st["trace"].view(-1, 32).cpu()[:G]
            t0 = int(t[:, 0][t[:, 0] > 0].min())
            us = lambda k: ((t[:, k][t[:, k] > 0] - t0).float() / 1000.0)
            usa = lambda k: ((t[:, k] - t0).float() / 1000.0)  # every CTA (rows where the stamp is 0 come out negative)
            names = {0: "entry", 1: "tma0", 2: "data0", 8: "ph1u", 3: "done", 13: "red", 7: "comb"}
            print(f"d1diag E={want} #{got}: " + " | ".join(f"{nm} {q(us(k))}" for k, nm in names.items()), flush=True)
            print(f"d1diag E={want} #{got} B: pollL {q(us(10))} | lastB {q(us(5))} | Bwait {q(us(6))} (n{int((t[:, 6] > 0).sum())}) | "
                  f"ph1 B in {q(us(9))}", flush=True)
            we = usa(16).new_tensor(((t[:, 16:24] - t0).float() / 1000.0).numpy())
            r0, r1, rd = usa(24), usa(25), usa(13)
            print(f"d1diag E={want} #{got} wend: slowest warp {q(we.max(1).values)} | reducer bpfull seen {q(r0)} | "
                  f"epi done {q(r1)} | slowest warp -> bpfull {q(r0 - we.max(1).values)} | bpfull -> epi {q(r1 - r0)} | "
                  f"epi -> red(13) {q(rd - r1)} | reducer cycles last unit {q(t[:, 26].float())}", flush=True)
            cb = t[:, 28:31]
            ok = cb[:, 0] > 0
            if int(ok.sum()):
                p0 = ((cb[ok, 0] - t0).float() / 1000.0)
                p1 = ((cb[ok, 1] - t0).float() / 1000.0)
                ce = ((t[ok, 7] - t0).float() / 1000.0)
                npoll = cb[ok, 2].float()
                lastred = float(rd.max())
                print(f"d1diag E={want} #{got} comb: first poll {q(p0)} | poll exit {q(p1)} | polls {q(npoll)} | "
                      f"exit -> comb end {q(ce - p1)} | last red {lastred:.2f} -> poll exit min/med/max "
                      f"{float(p1.min()) - lastred:.2f}/{float(p1.median()) - lastred:.2f}/{float(p1.max()) - lastred:.2f}", flush=True)
            dn = usa(3)
            late = torch.argsort(dn, descending=True)[:4].tolist()
            print(f"d1diag E={want} #{got} late CTAs: " + " ".join(
                f"c{c}: done {float(dn[c]):.2f} red {float(rd[c]):.2f} comb {float(usa(7)[c]):.2f}" for c in late), flush=True)
            got += 1
            if got >= _D1DIAG_REPS:
                break
'''.replace("@REPS@", str(a.reps))
k = full.index("\ndef prepare(weights):")
full = full[:k] + lab + "\n" + full[k:]
open(a.out, "w").write(full)
print("wrote", a.out)
