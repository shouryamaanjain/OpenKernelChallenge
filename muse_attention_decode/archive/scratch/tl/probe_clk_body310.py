# ======================================================== H200 probe at import: clock64 per-CTA timelines of the small shapes
def _probe_clk310():
    import time, math, statistics
    T0 = time.time()
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn
    def prn(*a): print(*a, flush=True)
    def gen(batch, ctx, layer, q_len, seed=1):
        g = torch.Generator(device=dev).manual_seed(seed)
        seq = torch.full((batch,), ctx, dtype=torch.int64, device=dev)
        pages_per = seq + q_len; max_pages = ctx + q_len; total = batch * max_pages
        perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
        pt = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
        for b in range(batch): pt[b, :int(pages_per[b])] = perm[b * max_pages:b * max_pages + int(pages_per[b])]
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
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st): fn(); fn()
        torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): fn()
        return gr
    NL1 = {0: 'start', 1: 'rows landed', 2: 'idx landed(post-sort)', 10: 'gathers issued', 3: 'prep done', 13: '2 tiles landed', 14: 'tile0 landed', 15: 'last tile landed', 4: 'loop end', 5: 'push start(cl wait)', 23: 'cluster_wait done', 6: 'pre-wait setup', 24: 'rx landed', 21: 'sums done', 22: 'finalized', 7: 'merged', 8: 'last-arriver', 9: 'global final'}
    NG3 = {0: 'start', 1: 'G idx issued', 2: 'G entries landed', 3: 'G first gathers issued', 4: 'C rows landed', 5: 'prologue done', 6: 'C0 first QK', 7: 'C1 first QK', 8: 'C2 first QK', 9: 'C0 loop end', 10: 'C1 loop end', 11: 'C2 loop end', 12: 'G loop end', 13: 'push done', 14: 'rx landed', 15: 'cluster merged', 16: 'last arriver'}
    prn("CLK", torch.cuda.get_device_name())
    NE = {0: 'start', 17: 'G inits seen (bar4)', 18: 'G entries landed (bar4)', 12: 'G first gathers issued', 14: 'C rows landed',
          15: 'C prologue end (pre bar1)', 16: 'prologue done (post sync)', 13: 'C0 first QK done', 1: 'C0 loop end', 2: 'C1 loop end',
          3: 'C2 loop end', 4: 'consumers met (bar7)', 5: 'staged (2nd bar7)', 6: '3-way merged', 7: 'push issued', 8: 'rx landed',
          9: 'merge loads done', 10: 'pre out store', 11: 'post out store'}
    for (B, layer, L, names) in [(1, "sliding", 8, NE), (1, "full", 8, NE), (16, "sliding", 8, NE)]:
        try:
            d = gen(B, 80000, layer, L)
            gr = graph(lambda: kernel_fn(d))
            runs = []
            for r in range(9):
                flush.sum(); PH.zero_(); torch.cuda.synchronize(); gr.replay(); torch.cuda.synchronize()
                P = PH.view(-1, 64).cpu().double()
                P = P[P[:, 0] > 0]
                rel = (P - P[:, :1]) / 1980.0   # us at 1.98 GHz, per CTA from its own start
                row = {}
                for c in range(64):
                    m = P[:, c] > 0
                    if m.any():
                        v = rel[m, c]
                        row[c] = (v.min().item(), v.median().item(), v.max().item(), int(m.sum()))
                runs.append(row)
            prn(f"CLK {'verify' if L == 8 else 'decode'}{B} {layer}: per-CTA us since own start (min/p50/max, median of 9)")
            for c in sorted(set().union(*[r.keys() for r in runs])):
                vals = [r[c] for r in runs if c in r]
                prn(f"  {c:2d} {names.get(c, str(c)):24s} {statistics.median(v[0] for v in vals):7.3f} {statistics.median(v[1] for v in vals):7.3f} {statistics.median(v[2] for v in vals):7.3f} n={vals[0][3]}")
            del d, gr
            torch.cuda.empty_cache()
        except Exception as ex:
            prn("ERR CLK", B, layer, L, repr(ex)[:300])
    prn(f"CLK done t={time.time() - T0:.1f}s")


try:
    _probe_clk310()
except Exception as _e:
    print("CLK failed", repr(_e)[:500], flush=True)
