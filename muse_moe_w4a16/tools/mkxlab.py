"""H200 lab for the external (alygg77 / vjeux WGS) kernel: its prepare() also compiles extra-define variants of its
MAIN build and times them graph-to-graph with a cold L2 on judge-like routings (several seeds per batch size), printing
one table. kernel_fn is the unchanged external kernel (so the judge's tests pass).

usage: python tools/mkxlab.py ext.py out.py 'tag=-DFLAG,-DFLAG2' ...   (a tag 'base' is always timed: MAIN defines)
       a variant spec may also be 'tag=SRC:path_to_external_file.py' (another external file's CUDA_SRC, MAIN defines)"""
import sys

ext_p, out_p = sys.argv[1], sys.argv[2]
specs = []
for a in sys.argv[3:]:
    tag, fl = a.split("=", 1)
    specs.append((tag, [f for f in fl.split(";" if ";" in fl else ",") if f]))  # ";" separates flags whose values hold commas
src = open(ext_p).read()
# list-valued -D flags (e.g. -DOKC_WGSA=112,120,...): commas are not valid in extension / module names
src = src.replace('.replace("@", "src").lower() for d in defines)', '.replace("@", "src").replace(",", "c").lower() for d in defines)')
assert "\ndef prepare(" in src
HYB = "\ndef _X_prepare(" in src  # a hybrid file (tools/mkhybrid.py): external names prefixed, its state under "ext"
lab = r'''

# ======================================== external-kernel lab (timing only, inside prepare) ========================================
_XLAB_VARIANTS = @VARIANTS@
_XLAB_SEEDS = [(128, 20221), (128, 31001), (128, 31002), (256, 20059), (256, 31003), (256, 31004), (64, 31005), (192, 31006),
               (384, 31007)]


def _xlab_inputs(bs, seed, device="cuda"):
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


def _xlab_useg(dbg, G, t00, tag, bs, seed):
    """per-segment stamps (tools/patch_useg.py): where each warpgroup's segment time goes, by phase and by whether the
    segment is the first of its token variant (NTT) on this CTA"""
    import statistics
    # (the kernel's USEG writes 16 segments per warpgroup: ((cta * 4 + wg) * 16 + i) * 8 + field; before Nov 3 this
    #  view used 32 and analysed warpgroups 0 / 2 of the even CTAs only)
    seg = dbg[G * 40:G * 40 + G * 4 * 16 * 8].view(G, 4, 16, 8).cpu()
    rows = []  # (cta, wg, i, pb, ntt, nst, split, first_ntt, wait1, body_per_stage, epi, flush, gap_prev)
    for c in range(G):
        for w in range(4):
            seen = set()
            prev_end = None
            for i in range(16):
                f = [int(x) for x in seg[c, w, i]]
                if f[0] == 0:
                    break
                info = f[4]
                pb, ntt, nst, split = info >> 24 & 1, info >> 16 & 255, info >> 8 & 255, info & 1
                firstn = (pb, ntt) not in seen
                seen.add((pb, ntt))
                us = lambda a, b: (b - a) / 1000.0 if a and b else float("nan")
                wait1 = us(f[0], f[1])
                body = us(f[1], f[2]) / max(nst, 1)
                epi = us(f[2], f[3])
                fl = us(f[5], f[7]) if f[5] and f[7] else float("nan")
                fk = f[6] >> 20 if f[5] else 0
                gap = us(prev_end, f[0]) if prev_end else float("nan")
                prev_end = f[3]
                rows.append((c, w, i, pb, ntt, nst, split, firstn, wait1, body, epi, fl, gap, (f[0] - t00) / 1000.0, fk))
    if not rows:
        print(f"xlab useg {tag} bs={bs}: no segment stamps", flush=True)
        return

    def st(vals):
        v = sorted(x for x in vals if x == x)
        if not v:
            return "-"
        return f"{v[len(v) // 2]:.2f}/{v[min(len(v) - 1, int(len(v) * 0.9))]:.2f}/{v[-1]:.2f}"

    for pb in (0, 1):
        R = [r for r in rows if r[3] == pb]
        if not R:
            continue
        segs_per = len(R) / (G * 4)
        print(f"xlab useg {tag} bs={bs:3d} s{seed} phase {'AB'[pb]}: {len(R)} segs ({segs_per:.1f}/wg) "
              f"wait1 {st(r[8] for r in R)} | stage {st(r[9] for r in R)} | epi {st(r[10] for r in R)} | "
              f"flush {st(r[11] for r in R)} | gap {st(r[12] for r in R)} (med/p90/max us)", flush=True)
        Q0 = [r for r in R if r[2] == 0]
        if Q0:
            print(f"    seg 0     : n {len(Q0)} wait1 {st(r[8] for r in Q0)} | stage {st(r[9] for r in Q0)} | "
                  f"epi {st(r[10] for r in Q0)} | nst {st(r[5] for r in Q0)}", flush=True)
        for fn in (True, False):
            Q = [r for r in R if r[7] == fn and r[2] > 0]
            if Q:
                print(f"    {'first-ntt' if fn else 'repeat   '} (not seg 0): n {len(Q)} wait1 {st(r[8] for r in Q)} | "
                      f"stage {st(r[9] for r in Q)} | epi {st(r[10] for r in Q)}", flush=True)
        for k in (1, 2, 3):
            Q = [r for r in R if r[14] == k]
            if Q:
                print(f"    flush kind {k}: n {len(Q)} dur {st(r[11] for r in Q)}", flush=True)
        for sp in (0, 1):
            Q = [r for r in R if r[6] == sp]
            if Q:
                print(f"    {'split' if sp else 'whole'}: n {len(Q)} epi {st(r[10] for r in Q)} | wait1 {st(r[8] for r in Q)}",
                      flush=True)
    # stage time by (phase, token variant): compute-bound variants run slower than the DRAM rate
    for pb in (0, 1):
        parts = []
        for nt in range(1, 9):
            Q = [r[9] for r in rows if r[3] == pb and r[4] == nt and r[5] >= 4]
            if len(Q) >= 8:
                Q.sort()
                parts.append(f"N{8 * nt}:{Q[len(Q) // 2]:.2f}({len(Q)})")
        if parts:
            print(f"    phase {'AB'[pb]} stage us by N (segments of >= 4 stages): " + " ".join(parts), flush=True)
    # unit-end synchronization: how many CTAs (warpgroup 0) end a segment in the same 1-us bin (phase A, B)
    for pb in (0, 1):
        ends = [r[13] + (r[8] if r[8] == r[8] else 0) + r[9] * r[5] + (r[10] if r[10] == r[10] else 0)
                for r in rows if r[3] == pb and r[1] == 0 and r[9] == r[9]]
        if ends:
            import collections
            hist = collections.Counter(int(e) for e in ends)
            top = sorted(hist.values(), reverse=True)
            busy = len(hist)
            print(f"    phase {'AB'[pb]} segment ends (wg0): {len(ends)} over {busy} 1-us bins, top bins {top[:5]} CTAs, "
                  f"mean {len(ends) / max(busy, 1):.1f}", flush=True)
    # per-CTA time budget of warpgroup 0: stages, first-stage waits, epilogues, flushes, gaps
    bud = {}
    for r in rows:
        if r[1] != 0:
            continue
        b = bud.setdefault(r[0], [0.0, 0.0, 0.0, 0.0, 0.0])
        for k, v in enumerate((r[9] * r[5] if r[9] == r[9] else 0, r[8], r[10], r[11], r[12])):
            b[k] += v if v == v else 0.0
    if bud:
        cols = list(zip(*bud.values()))
        med = [sorted(c)[len(c) // 2] for c in cols]
        print(f"    wg0 per-CTA budget (median us): stages {med[0]:.1f} | wait1 {med[1]:.1f} | epi {med[2]:.1f} | "
              f"flush {med[3]:.1f} | gap {med[4]:.1f}", flush=True)
    # per-CTA sum of non-stage time (wait1 + epi + gaps), median and max CTA
    tot = {}
    for r in rows:
        if r[1] != 0:
            continue
        x = (r[8] if r[8] == r[8] else 0) + (r[10] if r[10] == r[10] else 0) + (r[12] if r[12] == r[12] else 0)
        tot[r[0]] = tot.get(r[0], 0.0) + x
    v = sorted(tot.values())
    if v:
        print(f"    wg0 per-CTA boundary time (wait1 + epi + gap): med {v[len(v) // 2]:.1f} max {v[-1]:.1f} us", flush=True)
    # which CTAs end each phase last, and why (warpgroup 0): phase end, stage time, boundary time, segments; and whether
    # the phase-B end is inherited from the phase-A end
    try:
        def corr(a, b):
            ma, mb = sum(a) / len(a), sum(b) / len(b)
            va = sum((x - ma) ** 2 for x in a) ** 0.5
            vb = sum((y - mb) ** 2 for y in b) ** 0.5
            return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb) if va > 0 and vb > 0 else float("nan")
        PER = []
        for pb in (0, 1):
            per = {}
            for r in rows:
                if r[1] != 0 or r[3] != pb or r[9] != r[9]:
                    continue
                e = r[13] + (r[8] if r[8] == r[8] else 0) + r[9] * r[5] + (r[10] if r[10] == r[10] else 0)
                q = per.setdefault(r[0], [0.0, 0.0, 0.0, 0, 0, 0])  # end, stage sum, boundary sum, segs, splits, max ntt
                q[0] = max(q[0], e)
                q[1] += r[9] * r[5]
                q[2] += sum(x for x in (r[8], r[10], r[11], r[12]) if x == x)
                q[3] += 1
                q[4] += r[6]
                q[5] = max(q[5], r[4])
            PER.append(per)
            if len(per) < 8:
                continue
            ends = sorted(q[0] for q in per.values())
            n_ = len(ends)
            cs = list(per.keys())
            E = [per[c][0] for c in cs]
            print(f"    phase {'AB'[pb]} wg0 end spread: min {ends[0]:.1f} med {ends[n_ // 2]:.1f} p90 {ends[int(n_ * 0.9)]:.1f} "
                  f"max {ends[-1]:.1f} us | corr(end, stage sum) {corr(E, [per[c][1] for c in cs]):.2f} "
                  f"corr(end, boundary sum) {corr(E, [per[c][2] for c in cs]):.2f}", flush=True)
        if len(PER) == 2 and len(PER[0]) >= 8 and len(PER[1]) >= 8:
            cs = [c for c in PER[1] if c in PER[0]]
            A = [PER[0][c][0] for c in cs]
            B = [PER[1][c][0] for c in cs]
            D = [b - a for a, b in zip(A, B)]
            print(f"    A->B: corr(B end, A end) {corr(B, A):.2f} | B duration (B end - A end) med "
                  f"{sorted(D)[len(D) // 2]:.1f} min {min(D):.1f} max {max(D):.1f} | corr(B end, B duration) {corr(B, D):.2f} "
                  f"corr(B duration, B stage sum) {corr(D, [PER[1][c][1] for c in cs]):.2f}", flush=True)
            late = sorted(cs, key=lambda c: -PER[1][c][0])[:4]
            print("    B latest: " + " ".join(f"c{c}:A{PER[0][c][0]:.0f}/B{PER[1][c][0]:.0f}(Bst {PER[1][c][1]:.0f} Bbd "
                                             f"{PER[1][c][2]:.0f})" for c in late), flush=True)
    except Exception as ex:  # diagnostics only
        print(f"    (per-CTA end analysis failed: {ex!r})", flush=True)
    try:  # the A->B transition per CTA (wg0): last phase-A segment's epilogue, the gap to the first phase-B segment
        # (holds phase A's final, non-deferred flush + phase-B setup), the first phase-B segment's wait1 and stage time
        tr = []
        for c in range(G):
            ra = [r for r in rows if r[0] == c and r[1] == 0 and r[3] == 0]
            rb = [r for r in rows if r[0] == c and r[1] == 0 and r[3] == 1]
            if not ra or not rb:
                continue
            la, fb = max(ra, key=lambda r: r[2]), min(rb, key=lambda r: r[2])
            tr.append((la[10], fb[12], fb[8], fb[9]))
        if tr:
            print(f"    A->B transition (wg0, med/p90/max us): last-A epi {st(t[0] for t in tr)} | gap to first B seg "
                  f"{st(t[1] for t in tr)} | first-B wait1 {st(t[2] for t in tr)} | first-B stage {st(t[3] for t in tr)}", flush=True)
    except Exception as ex:
        print(f"    (transition analysis failed: {ex!r})", flush=True)
    try:  # per-CTA phase ends (wg0), for offline model comparison
        for pb in (0, 1):
            pe = {}
            for r in rows:
                if r[1] != 0 or r[3] != pb or r[9] != r[9]:
                    continue
                e = r[13] + (r[8] if r[8] == r[8] else 0) + r[9] * r[5] + (r[10] if r[10] == r[10] else 0)
                pe[r[0]] = max(pe.get(r[0], 0.0), e)
            if pe:
                print(f"xlab percta {tag} bs={bs} s{seed} {'AB'[pb]}: " + " ".join(f"{pe.get(c, -1):.1f}" for c in range(G)), flush=True)
    except Exception as ex:
        print(f"    (per-CTA dump failed: {ex!r})", flush=True)
    try:
        BIN = 2.0
        tl, act = {}, {}
        for r in rows:
            if r[1] != 0 or r[9] != r[9] or r[5] <= 0:
                continue
            t1 = r[13] + (r[8] if r[8] == r[8] else 0)
            for k in range(r[5]):
                tk = t1 + r[9] * (k + 1)
                b = int(tk // BIN)
                tl[b] = tl.get(b, 0) + 36864
            for b in range(int(t1 // BIN), int((t1 + r[9] * r[5]) // BIN) + 1):
                act.setdefault(b, set()).add(r[0])
        if tl:
            hi = max(tl)
            print(f"    stage-completion timeline (wg0, TB/s per {BIN:.0f}-us bin, CTAs in a stage): " +
                  " ".join(f"{b * BIN:.0f}:{tl.get(b, 0) / (BIN * 1e6):.2f}/{len(act.get(b, ()))}" for b in range(0, hi + 1)),
                  flush=True)
    except Exception as ex:
        print(f"    (timeline failed: {ex!r})", flush=True)


_XLAB_SC = {}


def _xlab_scratch(defs, shared, grid=None):
    """XSENT variants keep their own scratch (their xB must hold the sentinel between their launches; the other
    variants leave data there)"""
    # (PBPZF: ybuf stays zero between its own launches)
    key = "x" if "-DOKC_XSENT=1" in defs else ("zf" if "-DOKC_PBPZF=1" in defs else None)
    if key is None and any(d.startswith("-DOKC_WGSXR=") or d.startswith("-DOKC_MMAX=") for d in defs):
        key = "w32"  # (W32 builds: their own fixup / doneAs / ss layout)
    if "-DOKC_SFIN=1" in defs:  # SFIN: ybuf must hold the sentinel between its own launches (others leave data)
        key = (key or "") + "sf"
    if key is None and grid is not None:
        key = f"g{grid}"  # (GRID:n variants: the kernel's per-call generation / parity counters assume one grid size)
    if key is None:
        return shared
    if key not in _XLAB_SC:
        try:  # (SFIN files: the sentinel fill follows the owning build's EMAX: W32 builds MMAX 32 -> 256)
            _XLAB_SC[key] = _make_scratch("cuda", 256) if key.startswith("w32") else _make_scratch("cuda")
        except TypeError:
            _XLAB_SC[key] = _make_scratch("cuda")
    return _XLAB_SC[key]


_xlab_orig_prepare = prepare


def prepare(weights):
    import time, statistics, threading
    state = _xlab_orig_prepare(weights)
    sfx = state.get("sfx", ())
    _gx = int(__import__("os").environ.get("XLAB_GRID", "0") or 0)  # H200 emulation on the H100 (fewer SMs)
    if _gx:
        (state["ext"] if "ext" in state else state)["grid"] = _gx
        print(f"xlab: grid override {_gx} (H200 emulation)", flush=True)
    base = tuple(_main_defines(sfx)) + sfx
    variants = [("base", base)]
    vgrid = {}
    for tag, fl in _XLAB_VARIANTS:
        g_ = [int(f[5:]) for f in fl if f.startswith("GRID:")]
        if g_:
            vgrid[tag] = g_[0]
        variants.append((tag, base + tuple(f for f in fl if not f.startswith("GRID:"))))
    t0 = time.time()
    errs = {}
    def build(tag, d):
        try:
            _ext(d)
        except Exception as ex:  # a broken variant must not break the run
            errs[tag] = repr(ex)[:400]
    ths = [threading.Thread(target=build, args=(t, d)) for t, d in variants[1:] if t not in vgrid]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    print(f"xlab: built {len(variants)} variants in {time.time() - t0:.0f}s; failed: {errs}", flush=True)
    variants = [(t, d) for t, d in variants if t not in errs]
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    summary = []
    tot = {t: 0.0 for t, _ in variants}
    for bs, seed in _XLAB_SEEDS:
        d = _xlab_inputs(bs, seed)
        ids = d["topk_ids"].long().flatten()
        cnt = torch.bincount(ids[ids < 32], minlength=32)
        cs = sorted(cnt[cnt > 0].tolist(), reverse=True)
        graphs, ref = {}, None
        for tag, defs in variants:
            xr_ = [int(f.split("=")[1]) for f in defs if f.startswith("-DOKC_WGSXR=")]
            if xr_ and bs > xr_[0]:
                continue  # (an x slot of xr_ rows cannot take this batch)
            ext = _ext(defs)
            out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
            scv = _xlab_scratch(defs, state["scratch"], vgrid.get(tag))
            def fn(ext=ext, out=out, scv=scv, gv=vgrid.get(tag, state["grid"])):
                ext.okc_run(state["w"], scv, d["hidden_states"], d["topk_ids"], d["topk_weights"], out,
                            state["lo"], state["cnt"], gv)
            for _ in range(2):
                fn()
            torch.cuda.synchronize()
            if ref is None:
                ref = out.float().clone()
            err = float((out.float() - ref).norm() / ref.norm().clamp(min=1e-12))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            graphs[tag] = (g, err, out)  # (the graph writes into out, allocated outside it: keep it alive)
        tags = list(graphs)
        times = {t: [] for t in tags}
        for rep in range(40):
            for t in (tags if rep % 2 == 0 else tags[::-1]):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); graphs[t][0].replay(); b.record()
                times[t].append((a, b))
        torch.cuda.synchronize()
        med = {t: statistics.median(a.elapsed_time(b) * 1e3 for a, b in v) for t, v in times.items()}
        for t in tags:
            tot[t] += med[t]
            tot["base@" + t] = tot.get("base@" + t, 0.0) + med["base"]  # (each variant's total vs base on its seeds)
        line = (f"xlab bs={bs:3d} s{seed} ne={len(cs):2d} max={cs[0]:3d}: " +
                " | ".join(f"{t} {med[t]:7.1f}" + (f" (err {graphs[t][1]:.1e})" if graphs[t][1] > 1e-6 else "") for t in tags))
        summary.append(line)
        print(line, flush=True)
        del graphs
    print("xlab total: " + " | ".join(f"{t} {tot[t]:8.1f} ({100 * (tot[t] / tot['base@' + t] - 1):+.2f}%)"
                                      for t in tot if not t.startswith("base@") and tot.get("base@" + t)), flush=True)
    # per-CTA phase stamps of a variant built with -DOKC_DEBUG=1 (thread 0 of each CTA: DBG(k) -> dbg[cta * 8 + k])
    names = {0: "start", 1: "routed", 7: "gathered", 6: "joined", 2: "A done", 3: "B done", 4: "barrier", 5: "final"}
    for tag, defs in variants:
        if "-DOKC_DEBUG=1" not in defs:
            continue
        ext = _ext(defs)
        G = est["grid"] if "est" in dir() else state["grid"]
        xr_ = [int(f.split("=")[1]) for f in defs if f.startswith("-DOKC_WGSXR=")]
        for bs, seed in _XLAB_SEEDS:
            if xr_ and bs > xr_[0]:
                continue
            d = _xlab_inputs(bs, seed)
            out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
            dbg = torch.zeros(G * 40 + G * 4 * 32 * 8, dtype=torch.int64, device="cuda")
            sc = list(_xlab_scratch(defs, est["scratch"] if "est" in dir() else state["scratch"])) + [dbg]
            for _ in range(3):
                flush.sum()
                dbg.zero_()
                torch.cuda.synchronize()
                ext.okc_run(est["w"] if "est" in dir() else state["w"], sc, d["hidden_states"], d["topk_ids"], d["topk_weights"], out,
                            est["lo"] if "est" in dir() else state["lo"], est["cnt"] if "est" in dir() else state["cnt"], G)
                torch.cuda.synchronize()
            tt = dbg[:G * 8].view(G, 8).cpu().double()
            if not (tt[:, 0] > 0).any():
                print(f"xlab dbg {tag} bs={bs}: no stamps", flush=True)
                continue
            t00 = tt[:, 0][tt[:, 0] > 0].min()
            parts = []
            for k in (0, 1, 7, 6, 2, 3, 4, 5):
                col = tt[:, k][tt[:, k] > 0]
                if col.numel():
                    v = ((col - t00) / 1000.0).sort().values
                    parts.append(f"{names[k]} {v[0]:.1f}/{v[len(v) // 2]:.1f}/{v[-1]:.1f}")
            print(f"xlab dbg {tag} bs={bs:3d} s{seed}: " + " | ".join(parts), flush=True)
            t2 = dbg[G * 8:G * 8 + G * 32].view(G, 32).cpu().double()
            n2 = {0: "pre-ss", 1: "pre-gather", 8: "g-entry", 2: "g-loaded", 3: "g-stored", 4: "g-released", 5: "x-tma0",
                  6: "w-tma0", 7: "cons-st0", 9: "g2-in", 10: "g2-out"}
            parts2 = []
            for k in (0, 1, 8, 2, 3, 4, 9, 10, 6, 5, 7):
                col = t2[:, k][t2[:, k] > 0]
                if col.numel():
                    v = ((col - t00) / 1000.0).sort().values
                    parts2.append(f"{n2[k]} {v[0]:.1f}/{v[len(v) // 2]:.1f}/{v[-1]:.1f}")
            print(f"xlab dbg2 {tag} bs={bs:3d} s{seed}: " + " | ".join(parts2), flush=True)
            if "-DOKC_XSENT=1" in defs:
                rt = t2[:, 31]
                print(f"xlab xsent {tag} bs={bs:3d} s{seed}: tile reloads total {int(rt.sum())} max/CTA {int(rt.max())}", flush=True)
            if "-DOKC_USEG=1" in defs:
                _xlab_useg(dbg, G, t00, tag, bs, seed)
    for line in summary:
        print("sum " + line, flush=True)
    return state
'''
lab = lab.replace("@VARIANTS@", repr(specs))
if HYB:
    lab = (lab.replace("tuple(_main_defines(sfx))", "tuple(_X__main_defines(sfx))").replace("_ext(", "_X__ext(")
              .replace("_make_scratch(", "_X__make_scratch(")
              .replace('state["w"], scv', 'est["w"], scv').replace('_xlab_scratch(defs, state["scratch"], vgrid.get(tag))', '_xlab_scratch(defs, est["scratch"], vgrid.get(tag))')
              .replace('    sfx = state.get("sfx", ())\n', '    est = state["ext"]\n    sfx = est.get("sfx", ())\n')
              .replace('state["w"], state["scratch"]', 'est["w"], est["scratch"]')
              .replace('state["lo"], state["cnt"], state["grid"]', 'est["lo"], est["cnt"], est["grid"]')
              .replace('gv=vgrid.get(tag, state["grid"])', 'gv=vgrid.get(tag, est["grid"])')
              .replace('state["lo"], state["cnt"], gv)', 'est["lo"], est["cnt"], gv)'))
open(out_p, "w").write(src + lab)
compile(src + lab, out_p, "exec")
print(f"wrote {out_p}; variants {[t for t, _ in specs]}")
