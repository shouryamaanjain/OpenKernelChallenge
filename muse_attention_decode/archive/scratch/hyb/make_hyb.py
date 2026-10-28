# Build a check/official-run file: submission (kernel_fn = SRC) + an import-time H200 probe timing decode16/32 full with
# (a) the in-kernel sort, (b) SORT_L1 off on the original table, (c) SORT_L1 off on tables whose CTA chunks are bucket-
# sorted offline except their first U tiles (U in US). Timing only, synthetic inputs (same generator as make_ab).
import sys
src, out = sys.argv[1], sys.argv[2]
US = [int(u) for u in sys.argv[3].split(",")]
s = open(src).read()
body = r'''

# ======================================================== hybrid-presort probe at import (timing only)
def _hyb():
    import time, math, statistics
    T0 = time.time()
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn
    def prn(*a): print(*a, flush=True)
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
        with torch.cuda.stream(st):
            fn(); fn()
        torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        return gr
    xb = torch.zeros(1, device=dev)
    gbase = graph(lambda: xb.add_(1))
    G = globals()
    def call(d, srt):
        old = G["SORT_L1"]; G["SORT_L1"] = srt
        try:
            return kernel_fn(d)
        finally:
            G["SORT_L1"] = old
    prn("HYB", torch.cuda.get_device_name(), "US", US)
    for B in (16, 32):
        d = gen(B, 80000, "full", 1, "agentic")
        cfg = d["config"]; pt = d["page_table"]; MP = pt.shape[1]
        K, C = _split(B, 1, cfg, MP, 1)
        chunk = -(-MP // (K * C))
        tp = d["k_cache"].shape[0]; sh = 0
        while (tp >> sh) >= 256: sh += 1
        seq = d["seq_lens"].tolist()
        variants = [("insort", pt, True), ("unsorted", pt, False)]
        for U in US:
            srt = pt.clone()
            for b in range(B):
                for q in range(K * C):
                    lo, hi = q * chunk + 64 * U, min((q + 1) * chunk, seq[b])
                    if hi - lo > 64:
                        hi = lo + (hi - lo) // 64 * 64
                        seg = srt[b, lo:hi]
                        srt[b, lo:hi] = seg[torch.sort((seg >> sh).long(), stable=True).indices]
            variants.append((f"preU{U}", srt, False))
        gs = []
        for name, ptab, so in variants:
            dd = dict(d); dd["page_table"] = ptab
            gs.append(graph(lambda dd=dd, so=so: call(dd, so)))
        ts = [[] for _ in gs]; tb = []
        for rep in range(16):
            order = list(range(len(gs))) if rep % 2 == 0 else list(reversed(range(len(gs))))
            for k in order + [-1]:
                gr = gs[k] if k >= 0 else gbase
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b_ = torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b_.record(); torch.cuda.synchronize()
                (ts[k] if k >= 0 else tb).append(a.elapsed_time(b_) * 1e3)
        base = statistics.median(tb)
        prn(f"decode{B:3d} full  " + "  ".join(f"{n}: {statistics.median(t) - base:8.2f}" for (n, _, _), t in zip(variants, ts)))
        del d, gs
        torch.cuda.empty_cache()
    prn(f"HYB done t={time.time() - T0:.1f}s")


try:
    _hyb()
except Exception as _e:
    print("HYB failed", repr(_e)[:500], flush=True)
'''
body = body.replace("US = None", "")
open(out, "w").write(s + body.replace('prn("HYB", torch.cuda.get_device_name(), "US", US)', 'US = ' + repr(US) + '\n    prn("HYB", torch.cuda.get_device_name(), "US", US)'))
print("wrote", out)
