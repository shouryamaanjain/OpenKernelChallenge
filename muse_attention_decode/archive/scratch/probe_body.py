def _probe():
    import time, math, statistics
    T0 = time.time()
    dev = torch.device("cuda")

    def prn(*a):
        print(*a, flush=True)

    prn("PROBE", torch.cuda.get_device_name(), torch.version.cuda)
    FP8 = torch.float8_e4m3fn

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
        return {
            "qkv": qkv, "positions": positions, "cache_loc": cache_loc,
            "cache_seqlens": (seq + q_len).to(torch.int32),
            "cu_seqlens_q": torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev),
            "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
            "k_scale": torch.tensor(1.0, dtype=torch.float32, device=dev),
            "v_scale": torch.tensor(1.0, dtype=torch.float32, device=dev),
            "page_table": pt, "seq_lens": seq.to(torch.int32),
            "config": {"batch": batch, "q_len": q_len, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64,
                       "page_size": 1, "window": w, "rope_theta": 500000.0 if w else 0.0,
                       "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0},
        }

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

    def timeit(fns, reps=40):
        gs = [graph(f) for f in fns]
        ts = [[] for _ in gs]
        tb = []
        for rep in range(reps):
            for k, gr in enumerate(gs + [gbase]):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record()
                torch.cuda.synchronize()
                (ts[k] if k < len(gs) else tb).append(a.elapsed_time(b) * 1e3)
        base = statistics.median(tb)
        return [statistics.median(t) - base for t in ts]

    pbufs = {}

    def launch(data, K, C, flags, chunk=None):
        cfg = data["config"]
        batch, length = cfg["batch"], cfg["q_len"]
        max_pages = data["page_table"].shape[1]
        key = (batch, length, K, C, cfg["rope_theta"])
        if key not in pbufs:
            gpart = torch.empty(max(1, batch * 2 * K * 64 * 68), dtype=torch.float32, device=dev)
            counter = torch.zeros(batch * 2 * 64, dtype=torch.int32, device=dev)
            theta = cfg["rope_theta"] or 1.0
            inv_freq = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
            pbufs[key] = (gpart, counter, inv_freq)
        gpart, counter, inv_freq = pbufs[key]
        if chunk is None:
            chunk = -(-max_pages // (K * C)) if not cfg["window"] else 0
        out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
        _module().run(data["qkv"], data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"],
                      data["v_cache"], data["k_scale"], data["v_scale"], inv_freq, gpart, counter, out, batch,
                      length, 16, 2, 0, cfg["window"], 1 if cfg["rope_theta"] else 0, K, C, chunk, flags,
                      cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)
        return out

    def timeline(name, fn, names, reps=5):
        rows = []
        for r in range(reps):
            DBG.zero_(); flush.sum(); torch.cuda.synchronize()
            fn(); torch.cuda.synchronize()
            d = DBG.view(-1, 32).cpu()
            d = d[d[:, 0] > 0]
            rows.append(d)
        prn(f"TL {name}: ctas {rows[0].shape[0]}  (us from first CTA start; p0/p10/p50/p90/p100 over CTAs, median of {reps} runs)")
        for i, nm in enumerate(names):
            if not nm:
                continue
            qs = []
            for d in rows:
                t0 = d[:, 0].min()
                v = d[:, i]
                v = v[v > 0]
                if v.numel() == 0:
                    qs.append(None); continue
                v = ((v - t0).double() / 1000.0).sort().values
                n = v.numel()
                qs.append([v[0].item(), v[int(0.1 * (n - 1))].item(), v[int(0.5 * (n - 1))].item(), v[int(0.9 * (n - 1))].item(), v[-1].item(), n])
            qs = [q for q in qs if q is not None]
            if not qs:
                continue
            med = [statistics.median(q[j] for q in qs) for j in range(6)]
            prn(f"  {i:2d} {nm:12s} " + " ".join(f"{x:6.2f}" for x in med[:5]) + f"  n={int(med[5])}")

    L1N = ["start", "qkv_rows", "idx_landed", "prep_done", "tile0", "tile1", "tile_last", "loop_end", "clu_wait",
           "rx_all", "clu_merged", "last_arr", "end"]
    GN = ["start", "qkv_rows", "idx_landed", "prep_done", "c0_tile0", "c1_tile0", "c0_end", "c1_end", "rx_all",
          "clu_merged", "last_arr", "end"]

    def ref_check(name, out, ref):
        err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        if err > 1e-2:
            prn(f"  !! {name}: rel diff vs default {err:.3e}")

    # ---------------- decode 1 full
    try:
        d1f = gen(1, 80000, "full", 1)
        ref = launch(d1f, 14, 16, 0).clone()
        cfgs = [(14, 16, 0), (14, 16, 1024), (14, 16, 512), (8, 16, 0), (12, 16, 0), (15, 8, 0), (16, 8, 0), (16, 8, 512),
                (30, 8, 0), (32, 8, 0), (32, 4, 0), (32, 4, 512), (7, 16, 0), (16, 16, 0)]
        for K, C, f in cfgs:
            ref_check(f"d1f {K},{C},{f}", launch(d1f, K, C, f), ref)
        ts = timeit([lambda K=K, C=C, f=f: launch(d1f, K, C, f) for K, C, f in cfgs])
        prn("SWEEP decode1 full: " + "  ".join(f"({K},{C},{f}) {t:.2f}" for (K, C, f), t in zip(cfgs, ts)))
        timeline("decode1 full (14,16) 4st", lambda: launch(d1f, 14, 16, 0), L1N)
        timeline("decode1 full (16,8) 10st", lambda: launch(d1f, 16, 8, 512), L1N)
        timeline("decode1 full (32,4) 4st", lambda: launch(d1f, 32, 4, 0), L1N)
        del d1f
    except Exception as e:
        prn("ERR d1f", repr(e)[:300])
    prn(f"t={time.time() - T0:.1f}s")

    # ---------------- decode 1 sliding
    try:
        d1s = gen(1, 80000, "sliding", 1)
        ref = launch(d1s, 1, 16, 1).clone()
        cfgs = [(1, 16, 1), (1, 12, 1), (1, 8, 1), (1, 16, 0), (1, 14, 1)]
        for K, C, f in cfgs:
            ref_check(f"d1s {K},{C},{f}", launch(d1s, K, C, f), ref)
        ts = timeit([lambda K=K, C=C, f=f: launch(d1s, K, C, f) for K, C, f in cfgs], reps=60)
        prn("SWEEP decode1 sliding: " + "  ".join(f"({K},{C},{f}) {t:.2f}" for (K, C, f), t in zip(cfgs, ts)))
        timeline("decode1 sliding (1,16)", lambda: launch(d1s, 1, 16, 1), L1N)
        del d1s
    except Exception as e:
        prn("ERR d1s", repr(e)[:300])
    prn(f"t={time.time() - T0:.1f}s")

    # ---------------- verify 1 full
    try:
        v1f = gen(1, 80000, "full", 8)
        ref = launch(v1f, 15, 4, 98).clone()
        cfgs = [(15, 4, 98), (15, 4, 98 | 2048), (32, 2, 98), (16, 2, 98), (7, 8, 98), (15, 8, 0), (7, 16, 0), (14, 8, 0)]
        for K, C, f in cfgs:
            ref_check(f"v1f {K},{C},{f}", launch(v1f, K, C, f), ref)
        ts = timeit([lambda K=K, C=C, f=f: launch(v1f, K, C, f) for K, C, f in cfgs])
        prn("SWEEP verify1 full: " + "  ".join(f"({K},{C},{f}) {t:.2f}" for (K, C, f), t in zip(cfgs, ts)))
        timeline("verify1 full attn8g (15,4)", lambda: launch(v1f, 15, 4, 98), GN)
        timeline("verify1 full attn8g (32,2)", lambda: launch(v1f, 32, 2, 98), GN)
        del v1f
    except Exception as e:
        prn("ERR v1f", repr(e)[:300])
    prn(f"t={time.time() - T0:.1f}s")

    # ---------------- verify 1 sliding
    try:
        v1s = gen(1, 80000, "sliding", 8)
        ref = launch(v1s, 1, 14, 67).clone()
        cfgs = [(1, 14, 67), (1, 16, 67), (1, 12, 67), (1, 8, 67), (1, 14, 66)]
        for K, C, f in cfgs:
            ref_check(f"v1s {K},{C},{f}", launch(v1s, K, C, f), ref)
        ts = timeit([lambda K=K, C=C, f=f: launch(v1s, K, C, f) for K, C, f in cfgs], reps=60)
        prn("SWEEP verify1 sliding: " + "  ".join(f"({K},{C},{f}) {t:.2f}" for (K, C, f), t in zip(cfgs, ts)))
        timeline("verify1 sliding attn8g (1,14)", lambda: launch(v1s, 1, 14, 67), GN)
        del v1s
    except Exception as e:
        prn("ERR v1s", repr(e)[:300])
    prn(f"PROBE done t={time.time() - T0:.1f}s")
    pbufs.clear()
    torch.cuda.empty_cache()


try:
    _probe()
except Exception as _e:
    print("PROBE failed", repr(_e)[:500], flush=True)
