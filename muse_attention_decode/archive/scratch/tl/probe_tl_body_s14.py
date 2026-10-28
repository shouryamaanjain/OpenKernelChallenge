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
    NAMES = {'L1': {"0": "start", "1": "rows landed", "2": "idx landed", "10": "gathers issued", "16": "prep loop done", "3": "prep done", "13": "2 tiles landed", "17": "tile done w0", "18": "tile done w3", "4": "loop end", "5": "push start", "19": "push issued", "6": "pre-wait setup done", "7": "merged", "63": "smid+1", "21": "sums done", "22": "finalized", "23": "cluster_wait done", "14": "tile0 landed", "15": "last tile landed", "8": "last-arriver", "9": "global final", "24": "rx landed", "11": "raw landed (pre-sort)", "12": "hist done", "25": "scan done", "26": "scatter done"}, '8g3': {"0": "start", "1": "G idx issued", "2": "G entries landed", "3": "G first gathers issued", "4": "C rows landed", "5": "prologue done", "6": "C0 first QK", "7": "C1 first QK", "8": "C2 first QK", "9": "C0 loop end", "10": "C1 loop end", "11": "C2 loop end", "12": "G loop end", "13": "push done", "14": "rx landed", "15": "cluster merged", "16": "last arriver", "20": "stg stored+met", "21": "M rx loads issued", "22": "combine+shfl done", "23": "ss shfl done", "24": "pre out store", "25": "consumers met", "26": "C0 3-way merged", "27": "cluster_wait done", "30": "G entry (pre bar4)", "31": "G after bar4", "32": "G first idx issued", "33": "G idx arrives done", "34": "G gathers issued(all)", "35": "G t511 pre bar4 (own entries)", "40": "G384 pre-inits", "41": "G384 inits done", "42": "G384 pre cluster_arrive", "43": "G384 pre ptab", "44": "G384 after reord", "45": "t0 pre-inits"}}
    for (B, layer, L, spread, kn) in [(16, "sliding", 1, "agentic", "L1"), (32, "sliding", 1, "agentic", "L1"), (1, "sliding", 1, "fixed", "L1"),
                                      (1, "full", 1, "fixed", "L1"), (16, "sliding", 8, "agentic", "8g3"), (1, "sliding", 8, "fixed", "8g3"),
                                      (1, "full", 8, "fixed", "8g3")]:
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
            prn(f"TL {'verify' if L == 8 else 'decode'}{B} {layer} (min/p50/max us since the first stamp of any CTA, median of 7)")
            for c in sorted(set().union(*[r.keys() for r in runs])):
                vals = [r[c] for r in runs if c in r]
                prn(f"  {c:2d} {NAMES[kn].get(str(c), str(c)):24s} {statistics.median(v[0] for v in vals):7.2f} {statistics.median(v[1] for v in vals):7.2f} {statistics.median(v[2] for v in vals):7.2f} n={vals[0][3]}")
            del d, gr
            torch.cuda.empty_cache()
        except Exception as e:
            prn("ERR TL", B, layer, L, repr(e)[:200])
    prn(f"PROBE done t={time.time() - T0:.1f}s")


try:
    _probe()
except Exception as _e:
    print("PROBE failed", repr(_e)[:500], flush=True)
