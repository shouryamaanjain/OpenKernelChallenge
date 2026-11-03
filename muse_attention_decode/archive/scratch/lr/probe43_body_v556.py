

def _probe43():
    # attn8ys (verify16 / verify32 sliding) and attn8y (verify1 full) phase timelines from globaltimer stamps (lines P43)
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

    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)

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
        torch.cuda.synchronize()
        return gr

    NAMES = {0: "start", 2: "WG0 first QK", 3: "WG1 first QK", 4: "WG2 first QK", 5: "WG0 loop end", 6: "WG1 loop end", 7: "WG2 loop end",
             9: "pushed (pre rx wait)", 10: "rx landed", 11: "merged / red.adds", 12: "arrived", 13: "finalized (last cluster)",
             14: "prologue gathers issued", 15: "consumers past prologue", 16: "length known (gatherer)", 17: "entries landed (gatherer)"}
    ANAMES = {0: "start", 16: "length known (tid 0)", 14: "prologue gathers issued", 2: "first tile landed (all)",
              5: "loop end (warp 0)", 9: "cluster_wait done", 11: "merged (K = 1: end)"}
    LNAMES = {0: "start", 1: "length known (tid 0)", 2: "entries landed (tid 0)", 3: "all K/V landed (lean8s bar)",
              20: "warp 0 K/V landed", 21: "warp 1 K/V landed", 22: "warp 2 K/V landed", 23: "warp 3 K/V landed",
              24: "warp 4 K/V landed", 25: "warp 5 K/V landed", 26: "warp 6 K/V landed", 27: "warp 7 K/V landed",
              11: "merge start / pre-push", 12: "pushed (warp 0)", 13: "owner rx landed", 14: "owner stored (end)"}
    PH = torch.zeros(4096 * 64, dtype=torch.int64, device=dev)
    mod = _module()
    prn("P43", torch.cuda.get_device_name(), "| us after the earliest CTA start: min / p10 / p50 / p90 / max (median of 9 replays)")
    for (B, layer, L, spread, nm) in [(16, "sliding", 1, "agentic", "d16s attn_kernel"), (32, "sliding", 1, "agentic", "d32s attn_kernel"),
                                      (1, "full", 1, "fixed", "d1f attn_kernel D1F")]:
        TN = ANAMES
        try:
            d = gen(B, 80000, layer, L, spread)
            mod.set_ph(PH)
            gr = graph(lambda: kernel_fn(d))
            runs = []
            for r in range(9):
                flush.sum(); PH.zero_(); torch.cuda.synchronize(); gr.replay(); torch.cuda.synchronize()
                P = PH.view(-1, 64).cpu().double()
                P = P[P[:, 0] > 0]
                if len(P) == 0:
                    continue
                t0 = P[:, 0].min()
                rel = (P - t0) / 1000.0
                row = {}
                for c in TN:
                    msk = P[:, c] > 0
                    if msk.any():
                        v = rel[msk, c].sort().values
                        n = len(v)
                        row[c] = (v[0].item(), v[n // 10].item(), v[n // 2].item(), v[(9 * n) // 10].item(), v[-1].item(), n)
                runs.append(row)
            mod.set_ph(torch.zeros(0, dtype=torch.int64, device=dev))
            prn(f"P43 {nm} (B {B}, {layer}, L {L}): CTAs {len(P)}")
            try:   # per-CTA structure of the last replay: CTA index vs first tile / loop end (Spearman), deciles
                def rk(x):
                    o = x.argsort(); r_ = torch.empty_like(o); r_[o] = torch.arange(len(x)); return r_.double()
                def sp(a, b_):
                    ra, rb = rk(a), rk(b_); ra -= ra.mean(); rb -= rb.mean(); return (ra * rb).sum().item() / ((ra * ra).sum().sqrt() * (rb * rb).sum().sqrt()).item()
                idx = torch.arange(len(P)).double()
                ft, le = rel[:, 2], rel[:, 5]
                prn(f"P43   spearman idx~first {sp(idx, ft):+.2f}  idx~loopend {sp(idx, le):+.2f}  first~loopend {sp(ft, le):+.2f}")
                nd = 8; q = len(P) // nd
                prn("P43   loop end by CTA-index octile: " + " ".join(f"{le[k * q:(k + 1) * q].mean().item():.2f}" for k in range(nd)))
                prn("P43   first tile by CTA-index octile: " + " ".join(f"{ft[k * q:(k + 1) * q].mean().item():.2f}" for k in range(nd)))
                prn("P43   loop end by rank-in-cluster (x % 16) octile: " + " ".join(f"{le[(torch.arange(len(P)) % 16) // 2 == k].mean().item():.2f}" for k in range(8)))
            except Exception as e2:
                prn("P43 corr ERR", repr(e2)[:200])
            for c in TN:
                vals = [r[c] for r in runs if c in r]
                if not vals:
                    continue
                prn(f"P43   {c:2d} {TN[c]:26s} " + " ".join(f"{statistics.median(v[i] for v in vals):7.2f}" for i in range(5)) + f"  n={vals[0][5]}")
            del d, gr
            torch.cuda.empty_cache()
        except Exception as e:
            prn("P43 ERR", nm, repr(e)[:300])
            try:
                mod.set_ph(torch.zeros(0, dtype=torch.int64, device=dev))
            except Exception:
                pass
    prn(f"P43 done t={time.time() - T0:.1f}s")


try:
    _probe43()
except Exception as _e:
    print("P43 failed", repr(_e)[:500], flush=True)
