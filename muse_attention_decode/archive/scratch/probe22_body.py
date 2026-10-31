def _probe_sl22():
    import time, math, statistics
    T0 = time.time()
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn
    def prn(*a): print(*a, flush=True)
    def gen(batch, ctx, q_len, spread, seed=1):
        g = torch.Generator(device=dev).manual_seed(seed)
        if spread == "agentic":
            u = torch.rand((batch,), generator=g, device=dev)
            longest = math.ceil(ctx * 1.075)
            seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
        else:
            longest = ctx
            seq = torch.full((batch,), ctx, dtype=torch.int64, device=dev)
        pages_per = seq + q_len; max_pages = longest + q_len; total = batch * max_pages
        perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
        pt = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
        off = 0
        for b in range(batch):
            n = int(pages_per[b]); pt[b, :n] = perm[off:off + n]; off += n
        kc = torch.randn((total, 1, 2, 64), generator=g, device=dev).to(FP8)
        vc = torch.randn((total, 1, 2, 64), generator=g, device=dev).to(FP8)
        qkv = torch.randn((batch, q_len, 2560), generator=g, device=dev).to(torch.bfloat16)
        positions = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
        cache_loc = torch.gather(pt.long(), 1, positions.view(batch, q_len)).reshape(-1)
        return {"qkv": qkv, "positions": positions, "cache_loc": cache_loc, "cache_seqlens": (seq + q_len).to(torch.int32),
                "cu_seqlens_q": torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev),
                "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
                "k_scale": torch.tensor(1.0, dtype=torch.float32, device=dev), "v_scale": torch.tensor(1.0, dtype=torch.float32, device=dev),
                "page_table": pt, "seq_lens": seq.to(torch.int32),
                "config": {"batch": batch, "q_len": q_len, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64, "page_size": 1,
                           "window": 2048, "rope_theta": 500000.0, "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0}}
    flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)
    def graph(fn):
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st): fn(); fn()
        torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): fn()
        return gr
    NL = {1: "s landed", 2: "rows landed", 3: "entries landed", 4: "first gathers issued", 5: "Q prep done", 7: "loop end",
          8: "after cluster_wait", 9: "pushed", 10: "rx landed", 11: "stored"}
    NG = {2: "G bar4", 3: "G entries A", 4: "G prologue gathers", 6: "C rows landed", 7: "C prep done", 9: "after syncthreads",
          10: "WG0 first QK", 13: "G loop end", 14: "WG0 loop end", 17: "consumers met", 18: "rx landed", 19: "merged"}
    NLe = {1: "P landed", 2: "entries landed", 3: "sync1", 4: "q prep done", 5: "K/V landed+stored", 6: "sync2", 7: "w0 S max",
           8: "w0 PV done", 9: "w0 merged", 10: "w0 pushed", 11: "owner at rx wait", 12: "owner rx landed", 13: "owner summed", 14: "owner stored"}
    prn("SL22", torch.cuda.get_device_name())
    for (name, B, L, spread, names, last) in [("decode1 sliding", 1, 1, "fixed", NL, 11), ("decode16 sliding", 16, 1, "agentic", NL, 9),
                                              ("decode32 sliding", 32, 1, "agentic", NL, 9), ("verify1 sliding", 1, 8, "fixed", NLe, 14),
                                              ("verify16 sliding", 16, 8, "agentic", NG, 19)]:
        try:
            d = gen(B, 80000, L, spread)
            gr = graph(lambda: kernel_fn(d))
            runs, ghz = [], []
            for r in range(11):
                flush.sum(); PH.zero_(); torch.cuda.synchronize(); gr.replay(); torch.cuda.synchronize()
                P = PH.view(-1, 64).cpu().double()
                P = P[P[:, 0] > 0]
                ok = (P[:, 62] > 0) & (P[:, 63] > 0) & (P[:, last] > 0)
                if ok.any():
                    ghz.append(((P[ok, last] - P[ok, 0]) / (P[ok, 62] - P[ok, 63])).median().item())
                runs.append(P)
            G = statistics.median(ghz) if ghz else 1.83
            prn(f"SL22 {name}: clock {G:.3f} GHz; per-CTA us since own start (min/p10/p50/p90/max, median of 11)")
            for c in names:
                vals = []
                for P in runs:
                    m = P[:, c] > 0
                    if m.any():
                        v = ((P[m, c] - P[m, 0]) / (G * 1000)).sort().values; n = len(v)
                        vals.append((v[0].item(), v[n // 10].item(), v[n // 2].item(), v[(9 * n) // 10].item(), v[-1].item(), n))
                if vals:
                    prn(f"  {c:2d} {names[c]:22s} " + " ".join(f"{statistics.median(x[i] for x in vals):6.2f}" for i in range(5)) + f" n={vals[0][5]}")
            del d, gr
            torch.cuda.empty_cache()
        except Exception as ex:
            prn("ERR SL22", name, repr(ex)[:300])
    try:   # decode1 full (D1F instance): stamps 20.., clock from G60/G61 on the last arrivers
        NF = {21: "s landed", 22: "entries landed", 23: "first gathers issued", 24: "loop end", 25: "pushed", 26: "rx landed",
              27: "reds issued (pre arrive)", 28: "last arriver"}
        d = gen(1, 80000, 1, "fixed")
        d["config"]["window"] = 0; d["config"]["rope_theta"] = 0.0
        gr = graph(lambda: kernel_fn(d))
        runs = []
        for r in range(11):
            flush.sum(); PH.zero_(); torch.cuda.synchronize(); gr.replay(); torch.cuda.synchronize()
            P = PH.view(-1, 64).cpu().double(); runs.append(P[P[:, 20] > 0])
        G = 1.83
        Pl = runs[-1]; ok = (Pl[:, 60] > 0) & (Pl[:, 61] > 0)
        if ok.any(): G = ((Pl[ok, 28] - Pl[ok, 20]) / (Pl[ok, 60] - Pl[ok, 61])).median().item()
        prn(f"SL22 decode1 full: clock {G:.3f} GHz; per-CTA us since own start (min/p10/p50/p90/max, median of 11)")
        for c in NF:
            vals = []
            for P in runs:
                m = P[:, c] > 0
                if m.any():
                    v = ((P[m, c] - P[m, 20]) / (G * 1000)).sort().values; n = len(v)
                    vals.append((v[0].item(), v[n // 10].item(), v[n // 2].item(), v[(9 * n) // 10].item(), v[-1].item(), n))
            if vals:
                prn(f"  {c:2d} {NF[c]:22s} " + " ".join(f"{statistics.median(x[i] for x in vals):6.2f}" for i in range(5)) + f" n={vals[0][5]}")
    except Exception as ex:
        prn("ERR SL22 d1f", repr(ex)[:300])
    prn(f"SL22 done t={time.time() - T0:.1f}s")


try:
    _probe_sl22()
except Exception as _e:
    print("SL22 failed", repr(_e)[:500], flush=True)
