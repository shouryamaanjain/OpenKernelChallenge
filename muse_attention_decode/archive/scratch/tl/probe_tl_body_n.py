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
    NAMES = {'L1': {0: 'start', 1: 'rows landed', 2: 'idx landed', 10: 'gathers issued', 3: 'prep done', 13: '2 tiles landed', 14: 'tile0 landed', 15: 'last tile landed', 4: 'loop end', 5: 'push start', 6: 'rx landed', 7: 'merged', 8: 'last arriver', 9: 'end'}, '8g': {0: 'start', 1: 'G idx landed', 2: 'G first PD issued', 3: 'prologue rows landed', 4: 'prologue done', 5: 'C0 first QK', 6: 'C1 first QK', 7: 'C0 loop end', 8: 'C1 loop end', 9: 'rx landed', 10: 'cluster merged', 11: 'last arriver', 12: 'end', 13: 'G loop end', 14: 'T loop end', 15: 'C0 tile0 done', 16: 'C1 tile1 done', 17: 'C0 tile8 done', 18: 'C1 tile9 done', 19: 'push done', 20: 'G tile8 issued', 21: 'G last issued'}, '8q': {0: 'start', 1: 'G first QPD issued', 2: 'prologue done', 3: 'C00 first QK', 4: 'C01 first QK', 5: 'C10 first QK', 6: 'C11 first QK', 7: 'C00 loop end', 8: 'C01 loop end', 9: 'C10 loop end', 10: 'C11 loop end', 11: 'G loop end', 12: 'rx landed', 13: 'cluster merged', 14: 'last arriver', 15: 'end', 16: 'C00 tile0 done', 17: 'C01 tile1 done', 18: 'C10 tile0 done', 19: 'C11 tile1 done', 20: 'C00 tile4 done', 21: 'C01 tile5', 22: 'C10 tile4', 23: 'C11 tile5', 24: 'G tile6 issued', 25: 'G last issued', 26: 'push done(after cl wait)', 30: 'after sync (pre-atomic)'}}
    for (B, layer, L, spread, kn) in [(16, "sliding", 1, "agentic", "L1"), (32, "sliding", 1, "agentic", "L1"), (1, "sliding", 1, "fixed", "L1"),
                                      (16, "sliding", 8, "agentic", "8g"), (1, "sliding", 8, "fixed", "8g"), (16, "full", 8, "agentic", "8q"),
                                      (1, "full", 8, "fixed", "8g"), (1, "full", 1, "fixed", "L1")]:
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
                prn(f"  {c:2d} {NAMES[kn].get(c, str(c)):22s} {statistics.median(v[0] for v in vals):7.2f} {statistics.median(v[1] for v in vals):7.2f} {statistics.median(v[2] for v in vals):7.2f} n={vals[0][3]}")
            del d, gr
            torch.cuda.empty_cache()
        except Exception as e:
            prn("ERR TL", B, layer, L, repr(e)[:200])
    prn(f"PROBE done t={time.time() - T0:.1f}s")


try:
    _probe()
except Exception as _e:
    print("PROBE failed", repr(_e)[:500], flush=True)
