# ======================================================== H200 probe at import: end-of-kernel imbalance of the big shapes
def _probe_imb():
    import time, math, statistics
    T0 = time.time()
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn
    def prn(*a): print(*a, flush=True)
    def gen(batch, ctx, layer, q_len, spread="agentic", seed=1):
        g = torch.Generator(device=dev).manual_seed(seed)
        longest = math.ceil(ctx * 1.075)
        u = torch.rand((batch,), generator=g, device=dev)
        seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
        pages_per = seq + q_len; max_pages = longest + q_len; total = batch * max_pages
        perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
        pt = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
        offs = torch.cumsum(pages_per, 0) - pages_per
        pp, oo = pages_per.tolist(), offs.tolist()
        for b in range(batch): pt[b, :pp[b]] = perm[oo[b]:oo[b] + pp[b]]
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
                           "window": 0, "rope_theta": 0.0, "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0}}
    flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)
    def graph(fn):
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st): fn(); fn()
        torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): fn()
        return gr
    prn("IMB", torch.cuda.get_device_name())
    for (B, L, cols, first) in [(16, 1, (4,), 10), (32, 1, (4,), 10), (16, 8, (7, 8, 9, 10), 1), (32, 8, (7, 8, 9, 10), 1)]:
        try:
            d = gen(B, 80000, "full", L)
            gr = graph(lambda: kernel_fn(d))
            stats = []
            for r in range(7):
                flush.sum(); PH.zero_(); torch.cuda.synchronize(); gr.replay(); torch.cuda.synchronize()
                P = PH.view(-1, 64).cpu().double()
                P = P[P[:, 0] > 0]
                t0 = P[:, 0].min()
                ends = torch.stack([P[:, c] for c in cols], 1).max(1).values
                ok = ends > 0
                e = ((ends[ok] - t0) / 1e3).sort().values
                f = ((P[ok, first] - t0) / 1e3)
                n = e.numel()
                last = ((P[:, 15 if L == 8 else 9] - t0) / 1e3)
                last = last[P[:, 15 if L == 8 else 9] > 0]
                stats.append((f.median().item(), e[n // 10].item(), e[n // 4].item(), e[n // 2].item(), e[(3 * n) // 4].item(), e[(9 * n) // 10].item(), e[-1].item(), last.max().item() if last.numel() else 0.0, n))
            med = [statistics.median(s[i] for s in stats) for i in range(9)]
            prn(f"IMB {'verify' if L == 8 else 'decode'}{B} full: first-issue p50 {med[0]:.2f} | loop end p10 {med[1]:.2f} p25 {med[2]:.2f} p50 {med[3]:.2f} p75 {med[4]:.2f} p90 {med[5]:.2f} max {med[6]:.2f} | end {med[7]:.2f} | n {int(med[8])}")
            del d, gr
            torch.cuda.empty_cache()
        except Exception as ex:
            prn("ERR IMB", B, L, repr(ex)[:300])
    prn(f"IMB done t={time.time() - T0:.1f}s")


try:
    _probe_imb()
except Exception as _e:
    print("IMB failed", repr(_e)[:500], flush=True)
