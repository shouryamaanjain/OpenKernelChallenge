def _probe_gap21():
    import time, math, statistics
    T0 = time.time()
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn
    def prn(*a): print(*a, flush=True)
    def gen(batch, ctx, layer, q_len, seed=1):
        g = torch.Generator(device=dev).manual_seed(seed)
        u = torch.rand((batch,), generator=g, device=dev)
        longest = math.ceil(ctx * 1.075)
        seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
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
        w = 2048 if layer == "sliding" else 0
        return {"qkv": qkv, "positions": positions, "cache_loc": cache_loc, "cache_seqlens": (seq + q_len).to(torch.int32),
                "cu_seqlens_q": torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev),
                "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
                "k_scale": torch.tensor(1.0, dtype=torch.float32, device=dev), "v_scale": torch.tensor(1.0, dtype=torch.float32, device=dev),
                "page_table": pt, "seq_lens": seq.to(torch.int32),
                "config": {"batch": batch, "q_len": q_len, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64, "page_size": 1,
                           "window": w, "rope_theta": 500000.0 if w else 0.0, "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0}}
    def gen1(ctx, q_len, seed=1):   # batch 1: fixed length (the scored decode1/verify1 shapes)
        d = gen(1, ctx, "full", q_len, seed)
        return d
    flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)
    def graph(fn):
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st): fn(); fn()
        torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): fn()
        return gr
    NQ = {0: "start", 1: "C0 loop end", 2: "C1 loop end", 3: "C2 loop end", 4: "C3 loop end", 5: "push start", 6: "pre setmaxnreg", 7: "G pre cluster_wait",
          8: "rx landed", 9: "arrived", 11: "last arriver", 12: "finalized", 13: "G loop end"}
    NL = {32: "start", 33: "rows landed", 34: "entries landed", 35: "gathers issued", 36: "prep done", 42: "pair merged (loop end)", 43: "cluster_wait done",
          44: "rx landed", 45: "sums done", 49: "pre arrive_last", 50: "arrived", 51: "last arriver", 52: "final"}
    NV = {0: "start", 13: "C0 first QK", 1: "C0 loop end", 2: "C1 loop end", 3: "C2 loop end", 4: "consumers met", 6: "3-way merged", 7: "push issued",
          8: "rx landed", 9: "cluster merged", 10: "reds issued", 11: "arrived (all)", 12: "last arriver", 14: "finalized"}
    prn("GAP21", torch.cuda.get_device_name())
    for (B, L, names) in [(1, 8, NV), (16, 8, NQ), (16, 1, NL), (32, 8, NQ), (32, 1, NL)]:
        try:
            d = gen(B, 80000, "full", L) if B > 1 else gen1(80000, L)
            gr = graph(lambda: kernel_fn(d))
            runs = []
            for r in range(9):
                flush.sum(); PH.zero_(); torch.cuda.synchronize(); gr.replay(); torch.cuda.synchronize()
                P = PH.view(-1, 64).cpu().double()
                st = 0 if L == 8 else 32
                P = P[P[:, st] > 0]
                t0 = P[:, st].min()
                rel = (P - t0) / 1000.0
                row = {}
                for c in names:
                    m = P[:, c] > 0
                    if m.any():
                        v = rel[m, c].sort().values
                        n = len(v)
                        row[c] = (v[0].item(), v[n // 10].item(), v[n // 2].item(), v[(9 * n) // 10].item(), v[-1].item(), n)
                runs.append(row)
            prn(f"GAP21 {'verify' if L == 8 else 'decode'}{B} full: us after the earliest CTA start (min/p10/p50/p90/max, median of 9)")
            for c in names:
                vals = [r[c] for r in runs if c in r]
                if not vals: continue
                prn(f"  {c:2d} {names[c]:24s} " + " ".join(f"{statistics.median(v[i] for v in vals):7.2f}" for i in range(5)) + f" n={vals[0][5]}")
            del d, gr
            torch.cuda.empty_cache()
        except Exception as ex:
            prn("ERR GAP21", B, L, repr(ex)[:300])
    prn(f"GAP21 done t={time.time() - T0:.1f}s")


try:
    _probe_gap21()
except Exception as _e:
    print("GAP21 failed", repr(_e)[:500], flush=True)
