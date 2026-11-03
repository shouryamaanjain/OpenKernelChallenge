"""D1K development test: correctness against the reference (many routings, repeated calls, graph replays with fresh
inputs) and judge-like timing (cold L2 before every replay, fixed cost subtracted), split by local expert count.
usage: python dev/d1k_test.py [--flags -DX,-DY] [--reps 200] [--check 40] [--trace] [--base]"""
import argparse, contextlib, fcntl, importlib.util, statistics, sys, time
import torch

PDIR = "/work/muse_moe_w4a16"
sys.path.insert(0, PDIR)
sys.path.insert(0, PDIR + "/dev")
import reference as R  # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


d1k = load(PDIR + "/scratch/d1k_sspr.py", "d1k")  # (D1_SSPR patched copy)


@contextlib.contextmanager
def gpu_lock(path="/work/.gpu.lock"):
    with open(path, "w") as f:
        t0 = time.time()
        fcntl.flock(f, fcntl.LOCK_EX)
        if time.time() - t0 > 1:
            print(f"(waited {time.time() - t0:.0f}s for the GPU lock)", flush=True)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


_FLUSH = None


def flush_l2():
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    _FLUSH.sum()


def fixed_cost(reps=200):
    x = torch.zeros(1, device="cuda")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        x.add_(1)
    ev = []
    for _ in range(reps):
        flush_l2()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record()
        ev.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev)


def own_weights(sub, weights):
    dev = weights["w13"].device
    I = 4096
    ar8 = torch.arange(8, device=dev)
    mt1 = torch.arange(512, device=dev).view(512, 1)
    rows13 = torch.cat([8 * mt1 + ar8, I + 8 * mt1 + ar8], dim=1)
    rows2 = 16 * torch.arange(256, device=dev).view(256, 1) + torch.arange(16, device=dev)
    w1 = torch.empty((32, 512, 32, 1152), dtype=torch.uint8, device=dev)
    w2 = torch.empty((32, 256, 32, 1152), dtype=torch.uint8, device=dev)
    for e in range(32):
        w1[e] = sub._repack(weights["w13"][e], weights["w13_sf"][e], rows13)
        w2[e] = sub._repack(weights["w2"][e], weights["w2_sf"][e], rows2)
    return {"w1": w1, "w2": w2, "gs1": (weights["w13_gs"][:32].float() * 128.0).contiguous(),
            "gs2": (weights["w2_gs"][:32].float() * 128.0).contiguous(),
            "postw": (1.0 + weights["post_norm_w"].float()).contiguous(),
            "grid": torch.cuda.get_device_properties(dev).multi_processor_count}


def nexp(data):
    ids = data["topk_ids"].flatten()
    return int(((ids >= 0) & (ids < 32)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", default="")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--check", type=int, default=40)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--base", default="", help="also time this submission's kernel_fn on the same inputs")
    ap.add_argument("--grid", type=int, default=0)
    ap.add_argument("--synthE", default="", help="comma list: time synthetic bs-1 routings with exactly these local expert counts")
    a = ap.parse_args()
    flags = [f for f in a.flags.split(",") if f] + (["-DD1_TRACE"] if a.trace else [])
    sub = load(PDIR + "/sub_v180f.py", "subbase")
    torch.manual_seed(0)
    weights = R.generate_weights(R.WEIGHTS_SEED)
    own = own_weights(sub, weights)
    if "-DD1_CSC" in flags:  # D1_CSC: the A path's compressed unit copies (35072 B per unit)
        ok = True
        for key in ("w1", "w2"):
            packed = []
            for e in range(32):
                c, o = sub._csc_pack(own[key][e])
                packed.append(c)
                ok = ok and o
            own[key] = torch.stack(packed).contiguous()
        print(f"D1_CSC: compressed copies built, fit {ok}", flush=True)
    if a.grid:
        own["grid"] = a.grid
    mod = d1k.build(flags)
    st = d1k.make_state(own, "cuda")
    base = None
    if a.base:
        bs_mod = load(a.base, "basesub")
        bstate = bs_mod.prepare(weights)
        if a.grid and isinstance(bstate, dict) and "own" in bstate:
            bstate["own"]["grid"] = a.grid
        base = (bs_mod, bstate)
    with gpu_lock():
        # correctness: fresh routings, each run twice (alternating copies)
        bad = 0
        for i in range(a.check):
            data = R.generate_input(1, "ep8", seed=7000 + i)
            for rep in range(2):
                out = d1k.run(mod, data, own, st)
                torch.cuda.synchronize()
                ok, msg = R.check_implementation(data, out, weights)
                if not ok:
                    bad += 1
                    print(f"FAIL seed {7000 + i} rep {rep} E={nexp(data)}: {msg}")
        print(f"check: {2 * a.check - bad}/{2 * a.check} ok")
        # timing: graph with static inputs, fresh routing copied in every repetition
        data0 = R.generate_input(1, "ep8", seed=1)
        sx, sid, stw = data0["hidden_states"].clone(), data0["topk_ids"].clone(), data0["topk_weights"].clone()
        sdata = {"hidden_states": sx, "topk_ids": sid, "topk_weights": stw, "config": data0["config"]}
        sout = torch.empty((1, 4096), dtype=torch.bfloat16, device="cuda")
        d1k.run(mod, sdata, own, st, sout)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            d1k.run(mod, sdata, own, st, sout)
        gb = None
        if base:
            bmod, bstate = base
            bout = bmod.kernel_fn(sdata, bstate)
            torch.cuda.synchronize()
            gb = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gb):
                bout = bmod.kernel_fn(sdata, bstate)
        fc = fixed_cost()
        res, resb = {}, {}
        gbad = 0
        synth = [int(v) for v in a.synthE.split(",") if v]
        for i in range(a.reps):
            if synth:
                Ew = synth[i % len(synth)]
                gn = torch.Generator(device="cuda").manual_seed(20000 + i)
                perm = torch.randperm(32, generator=gn, device="cuda")[:Ew]
                other = 32 + torch.randperm(224, generator=gn, device="cuda")[:8 - Ew]
                ids = torch.cat([perm, other]).to(torch.int32).view(1, 8)
                wts = torch.rand((1, 8), generator=gn, device="cuda")
                d = {"hidden_states": torch.randn((1, 4096), generator=gn, device="cuda").to(torch.bfloat16),
                     "topk_ids": ids, "topk_weights": (wts / wts.sum()).float(), "config": data0["config"]}
            else:
                d = R.generate_input(1, "ep8", seed=20000 + i)
            sx.copy_(d["hidden_states"]); sid.copy_(d["topk_ids"]); stw.copy_(d["topk_weights"])
            E = nexp(d)
            for which in ((0, 1) if i % 2 == 0 else (1, 0)):
                if which == 1 and gb is None:
                    continue
                gg = g if which == 0 else gb
                flush_l2()
                ea, eb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ea.record(); gg.replay(); eb.record()
                torch.cuda.synchronize()
                (res if which == 0 else resb).setdefault(E, []).append(ea.elapsed_time(eb) * 1e3 - fc)
            if i % 20 == 0:
                ok, msg = R.check_implementation(d, sout, weights)
                if not ok:
                    gbad += 1
                    print(f"graph FAIL rep {i}: {msg}")
                if gb is not None:
                    ok, msg = R.check_implementation(d, bout, weights)
                    if not ok:
                        print(f"base graph FAIL rep {i}: {msg}")
        print(f"fixed cost {fc:.2f} us; graph checks bad {gbad}")
        for E in sorted(res):
            line = f"E={E}: n {len(res[E]):3d} d1k {statistics.median(res[E]):6.2f} us"
            if E in resb:
                line += f" | base {statistics.median(resb[E]):6.2f} us | ratio {statistics.median(resb[E]) / statistics.median(res[E]):.3f}"
            print(line)
        allv = [v for vs in res.values() for v in vs]
        print(f"all: d1k median {statistics.median(allv):.2f} us" + (
            f" | base {statistics.median([v for vs in resb.values() for v in vs]):.2f}" if resb else ""))
        if a.trace:
            # one traced replay of a 2- and a 3-expert routing
            for want in (2, 3):
                for i in range(200):
                    d = R.generate_input(1, "ep8", seed=30000 + i)
                    if nexp(d) == want:
                        break
                sx.copy_(d["hidden_states"]); sid.copy_(d["topk_ids"]); stw.copy_(d["topk_weights"])
                st["trace"].zero_()
                flush_l2()
                g.replay()
                torch.cuda.synchronize()
                t = st["trace"].view(-1, 32).cpu()
                G = own["grid"]
                t0 = int(t[:G, 0][t[:G, 0] > 0].min())
                names = {0: "entry", 1: "tma0", 2: "data0", 8: "ph1 unit", 10: "pollL", 5: "lastB", 6: "Bwait", 9: "ph1 B in", 3: "units done", 13: "red done", 12: "comb polled", 7: "comb end"}
                parts = []
                for k, nm in names.items():
                    v = t[:G, k]
                    v = v[v > 0]
                    if len(v):
                        us = (v - t0).float() / 1000.0
                        parts.append(f"{nm} {us.min():.2f}/{us.median():.2f}/{us.max():.2f} (n{len(v)})")
                print(f"trace E={want}: " + " | ".join(parts))
                d0 = (t[:G, 2] - t0).float() / 1000.0
                en = (t[:G, 3] - t0).float() / 1000.0
                print(f"   units-done spread {en.max() - en.min():.2f} us; corr(data0, done) {torch.corrcoef(torch.stack([d0, en]))[0, 1]:.2f}")
                late = torch.argsort(en, descending=True)[:6].tolist()
                print("   late CTAs: " + " ".join(f"c{c}:d0 {d0[c]:.2f} end {en[c]:.2f}" for c in late))
                if "-DD1_WEND" in flags:
                    we = (t[:G, 16:24] - t0).float() / 1000.0
                    r0 = (t[:G, 24] - t0).float() / 1000.0
                    r1 = (t[:G, 25] - t0).float() / 1000.0
                    rd = (t[:G, 13] - t0).float() / 1000.0
                    w0 = we[:, 0]
                    lag = we.max(1).values - we.min(1).values
                    q = lambda v: f"{v.min():.2f}/{v.median():.2f}/{v.max():.2f}"
                    print(f"   wend: warp0 {q(w0)} | slowest warp {q(we.max(1).values)} | per-CTA warp spread {q(lag)}")
                    print(f"   which warp is last (counts): " + " ".join(str(int((we.argmax(1) == w).sum())) for w in range(8)))
                    print(f"   reducer last unit: bpfull seen {q(r0)} | epilogue done {q(r1)} | red(13) {q(rd)}")
                    print(f"   per CTA: slowest warp -> bpfull seen {q(r0 - we.max(1).values)} | bpfull -> epi done {q(r1 - r0)}")
                    print(f"   reducer cycles: last unit {q(t[:G, 26].float())} | mean per unit {q(t[:G, 27].float())}")
                    continue
                if "-DD1_SWPROF" in flags:
                    for w in range(4):
                        pr = t[:G, 16 + 4 * w: 20 + 4 * w].clone()
                        nn = (pr[:, 3] >> 40).float().clamp(min=1)
                        pbt = (pr[:, 3] & ((1 << 40) - 1)).float()
                        nsw = (pr[:, 2] >> 40).float()
                        swt = (pr[:, 2] & ((1 << 40) - 1)).float()
                        print(f"   swprof warp {w}: units {nn.median():.0f} B/unit {(pbt / nn).median():.0f} | switches {nsw.median():.0f} "
                              f"cycles/switch {(swt / nsw.clamp(min=1)).median():.0f} of which bflag wait {(pr[:, 0].float() / nsw.clamp(min=1)).median():.0f} "
                              f"| non-switch B/unit {((pbt - swt) / (nn - nsw).clamp(min=1)).median():.0f} | mma/unit {(pr[:, 1].float() / nn).median():.0f}")
                    continue
                if "-DD1_PROF" in flags:
                    for w in range(4):
                        pr = t[:G, 16 + 4 * w: 20 + 4 * w].clone()
                        nn = (pr[:, 3] >> 40).float().clamp(min=1)
                        pbt = (pr[:, 3] & ((1 << 40) - 1)).float()
                        print(f"   prof warp {w}: per unit cycles: wait {(pr[:, 0].float() / nn).median():.0f} B {(pbt / nn).median():.0f} mma {(pr[:, 1].float() / nn).median():.0f} post {(pr[:, 2].float() / nn).median():.0f} (units/CTA {nn.median():.1f})")
                    continue
                lt = t[:G, 16:32]
                lt = ((lt[lt > 0] - t0).float() / 1000.0)
                nb = int(lt.max().item()) + 1
                hist = torch.histc(lt, bins=nb, min=0, max=nb)
                print("   units landed per us (x 36 KB -> TB/s):", " ".join(f"{h * 36864 / 1e6:.2f}" for h in hist.tolist()))


if __name__ == "__main__":
    main()
