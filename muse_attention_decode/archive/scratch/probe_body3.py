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

    def sweep(name, data, cfgs, reps=20, check=True):
        try:
            if check:
                ref = launch(data, *cfgs[0]).clone()
                for c in cfgs[1:]:
                    out = launch(data, *c)
                    err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
                    if err > 1e-2:
                        prn(f"  !! {name} {c}: rel diff {err:.2e}")
            ts = timeit([lambda c=c: launch(data, *c) for c in cfgs], reps=reps)
            prn(f"SWEEP {name}: " + "  ".join(f"{c} {t:.2f}" for c, t in zip(cfgs, ts)))
        except Exception as e:
            prn(f"ERR {name}", repr(e)[:300])

    # ---------------- verify 16/32 full (attn8v): normal / consumers only (no gathers past the ring) / producers only
    for B in (16, 32):
        try:
            d = gen(B, 80000, "full", 8, spread="agentic")
            K, C = _split(B, 8, d["config"], d["page_table"].shape[1], 1)
            cfgs = [(K, C, 32768 | (f << 20)) for f in (0, 1, 2, 3)]
            ts = timeit([lambda c=c: launch(d, *c) for c in cfgs], reps=10)
            prn(f"ATTN8V verify{B} full (K={K}, C={C}): normal {ts[0]:.1f}  consumers-only {ts[1]:.1f}  producers-only {ts[2]:.1f}  neither {ts[3]:.1f}")
            del d
            torch.cuda.empty_cache()
        except Exception as e:
            prn("ERR attn8v", repr(e)[:300])
    prn(f"t={time.time() - T0:.1f}s")

    # ---------------- decode 1 full: ring depth x split
    d1f = gen(1, 80000, "full", 1)
    sweep("decode1 full", d1f, [(14, 16, 1024), (14, 16, 8192), (14, 16, 0), (12, 16, 1024), (13, 16, 1024), (11, 16, 1024), (15, 8, 1024), (16, 8, 1024), (16, 8, 8192), (14, 16, 1024 | 4)])
    del d1f
    # ---------------- decode 16/32 full: ring depth 2 / 3 / 4
    for B in (16, 32):
        d = gen(B, 80000, "full", 1, spread="agentic")
        K, C = _split(B, 1, d["config"], d["page_table"].shape[1], 1)
        sweep(f"decode{B} full", d, [(K, C, 1024), (K, C, 8192), (K, C, 0)], reps=10)
        del d
        torch.cuda.empty_cache()
    prn(f"t={time.time() - T0:.1f}s")
    # ---------------- q_len 1 sliding B=16/32: cluster size
    d16 = gen(16, 80000, "sliding", 1, spread="agentic")
    sweep("decode16 sliding", d16, [(1, 12, 0), (1, 8, 0), (1, 7, 0), (1, 6, 0), (1, 16, 0)], reps=40)
    del d16
    d32 = gen(32, 80000, "sliding", 1, spread="agentic")
    sweep("decode32 sliding", d32, [(1, 7, 0), (1, 6, 0), (1, 5, 0), (1, 4, 0), (1, 8, 0)], reps=40)
    del d32
    # ---------------- verify 1 sliding: cluster size x page-table prefetch
    v1s = gen(1, 80000, "sliding", 8)
    sweep("verify1 sliding", v1s, [(1, 14, 66), (1, 14, 67), (1, 12, 66), (1, 12, 67), (1, 16, 66), (1, 10, 66)], reps=60)
    del v1s
    # ---------------- verify 16/32 sliding (attn8g): cluster size
    v16s = gen(16, 80000, "sliding", 8, spread="agentic")
    sweep("verify16 sliding", v16s, [(1, 3, 66), (1, 2, 66), (1, 4, 66)], reps=40)
    del v16s
    v32s = gen(32, 80000, "sliding", 8, spread="agentic")
    sweep("verify32 sliding", v32s, [(1, 2, 66), (1, 3, 66), (1, 1, 66)], reps=40)
    del v32s
    prn(f"PROBE done t={time.time() - T0:.1f}s")
    pbufs.clear()
    torch.cuda.empty_cache()


try:
    _probe()
except Exception as _e:
    print("PROBE failed", repr(_e)[:500], flush=True)
