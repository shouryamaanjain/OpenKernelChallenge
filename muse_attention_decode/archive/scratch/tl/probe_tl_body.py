# ======================================================== H200 probe at import: balance ceiling + timelines
def _probe():
    import time, math, statistics
    T0 = time.time()
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn

    def prn(*a):
        print(*a, flush=True)

    def gen(batch, ctx, layer, q_len, spread="fixed", seed=1):
        g = torch.Generator(device=dev).manual_seed(seed)
        longest = ctx if spread == "fixed" else math.ceil(ctx * 1.075)
        if spread == "fixed":
            seq = torch.full((batch,), ctx, dtype=torch.int64, device=dev)
        else:
            u = torch.rand((batch,), generator=g, device=dev)
            seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
        pages_per = seq + q_len
        max_pages = longest + q_len
        total = batch * max_pages
        perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
        pt = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
        offs = torch.cumsum(pages_per, 0) - pages_per
        pp, oo = pages_per.tolist(), offs.tolist()
        for b in range(batch):
            pt[b, :pp[b]] = perm[oo[b]:oo[b] + pp[b]]
        kc = torch.randn((total, 1, 2, 64), generator=g, device=dev).to(FP8)
        vc = torch.randn((total, 1, 2, 64), generator=g, device=dev).to(FP8)
        qkv = torch.randn((batch, q_len, 2560), generator=g, device=dev).to(torch.bfloat16)
        positions = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
        cache_loc = torch.gather(pt.long(), 1, positions.view(batch, q_len)).reshape(-1)
        w = 2048 if layer == "sliding" else 0
        return {"qkv": qkv, "positions": positions, "cache_loc": cache_loc, "cache_seqlens": (seq + q_len).to(torch.int32),
                "cu_seqlens_q": torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev),
                "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
                "k_scale": torch.tensor(1.0, dtype=torch.float32, device=dev), "v_scale": torch.tensor(1.0, dtype=torch.float32, device=dev),
                "page_table": pt, "seq_lens": seq.to(torch.int32),
                "config": {"batch": batch, "q_len": q_len, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64, "page_size": 1,
                           "window": w, "rope_theta": 500000.0 if w else 0.0, "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0}}

    flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)

    def graph(fn):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            fn(); fn()
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        return gr

    xb = torch.zeros(1, device=dev)
    gbase = graph(lambda: xb.add_(1))

    def timed(gs, reps):
        ts = [[] for _ in gs]; tb = []
        for rep in range(reps):
            order = list(range(len(gs))) if rep % 2 == 0 else list(reversed(range(len(gs))))
            for k in order + [-1]:
                gr = gs[k] if k >= 0 else gbase
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record(); torch.cuda.synchronize()
                (ts[k] if k >= 0 else tb).append(a.elapsed_time(b) * 1e3)
        base = statistics.median(tb)
        return [statistics.median(t) - base for t in ts]

    prn("PROBE", torch.cuda.get_device_name())
    # (A) balance ceiling: equal lengths (fixed 80K, max_pages 80K) vs agentic (+-7.5%, max_pages 86K)
    for (B, L) in [(16, 8), (32, 8), (16, 1), (32, 1)]:
        try:
            da = gen(B, 80000, "full", L, "agentic"); df = gen(B, 80000, "full", L, "fixed")
            ga = graph(lambda: kernel_fn(da)); gf = graph(lambda: kernel_fn(df))
            ta, tf = timed([ga, gf], 15)
            prn(f"BAL {'verify' if L == 8 else 'decode'}{B} full: agentic {ta:8.2f}  fixed80K {tf:8.2f}  ratio {tf / ta:.3f}")
            del da, df, ga, gf
            torch.cuda.empty_cache()
        except Exception as e:
            prn("ERR BAL", B, L, repr(e)[:200])
    # (B) per-CTA timelines
    NAMES = TL_NAMES
    for (B, layer, L, spread) in [(16, "sliding", 1, "agentic"), (32, "sliding", 1, "agentic"), (1, "sliding", 1, "fixed"),
                                  (16, "sliding", 8, "agentic"), (1, "sliding", 8, "fixed"), (16, "full", 8, "agentic"), (1, "full", 8, "fixed"), (1, "full", 1, "fixed")]:
        try:
            d = gen(B, 80000, layer, L, spread)
            gr = graph(lambda: kernel_fn(d))
            runs = []
            for r in range(7):
                flush.sum(); PH.zero_(); torch.cuda.synchronize(); gr.replay(); torch.cuda.synchronize()
                P = PH.view(-1, 64).cpu().double()
                P = P[P.max(1).values > 0]
                t0 = P[P > 0].min()
                row = {}
                for c in range(64):
                    v = P[:, c]; v = v[v > 0]
                    if v.numel():
                        v = (v - t0) / 1e3
                        row[c] = (v.min().item(), v.median().item(), v.max().item(), v.numel())
                runs.append(row)
            prn(f"TL {'verify' if L == 8 else 'decode'}{B} {layer} (min/p50/max us, median of 7)")
            for c in sorted(set().union(*[r.keys() for r in runs])):
                vals = [r[c] for r in runs if c in r]
                prn(f"  {c:2d} {NAMES.get(c, str(c)):18s} {statistics.median(v[0] for v in vals):7.2f} {statistics.median(v[1] for v in vals):7.2f} {statistics.median(v[2] for v in vals):7.2f} n={vals[0][3]}")
            del d, gr
            torch.cuda.empty_cache()
        except Exception as e:
            prn("ERR TL", B, layer, L, repr(e)[:200])
    prn(f"PROBE done t={time.time() - T0:.1f}s")


try:
    _probe()
except Exception as _e:
    print("PROBE failed", repr(_e)[:500], flush=True)
