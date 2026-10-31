

# ======================================================== H200 timeline probe (attn8b, verify16/32 full)
def _probe25():
    import math
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn
    def gen(batch, ctx, q_len, seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        longest = math.ceil(ctx * 1.075)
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
    print("P25", torch.cuda.get_device_name(0), flush=True)
    for B, seed in ((16, 610), (32, 612)):
        data = gen(B, 80000, 8, seed)
        for rep in range(5):
            flush.sum(); torch.cuda.synchronize()
            kernel_fn(data); torch.cuda.synchronize()
        key = [kk for kk in _bufs if isinstance(kk, tuple) and len(kk) > 2 and kk[0] == B and kk[1] == 8][0]
        gp = _bufs[key][0]
        d = gp[B * 128 * 68:].view(torch.int64)[:132 * 12].view(132, 12).cpu()
        t0 = d[:, 0][d[:, 0] > 0].min().item()
        rows = []
        for q in range(132):
            if d[q, 0] == 0: continue
            f = lambda i: (d[q, i].item() - t0) / 1e3 if d[q, i].item() > 0 else -1.0
            rows.append(dict(q=q, st=f(0), ge=f(1), w0=f(2), w1=f(3), fl=f(4), gb=f(5), me=f(8), nta=d[q, 6].item() >> 32,
                             ntb=d[q, 6].item() & 0xffffffff, sm=d[q, 9].item(), b=d[q, 10].item(), bb=d[q, 11].item() - 1))
        print(f"P25 verify{B} full: {len(rows)} CTAs", flush=True)
        for name in ("st", "ge", "w0", "w1", "me"):
            v = sorted(r[name] for r in rows)
            print(f"P25   {name:3s} min {v[0]:7.2f} p10 {v[len(v)//10]:7.2f} p50 {v[len(v)//2]:7.2f} p90 {v[9*len(v)//10]:7.2f} max {v[-1]:7.2f}", flush=True)
        sw = [r for r in rows if r["ntb"] > 0]
        ns = [r for r in rows if r["ntb"] == 0]
        print("P25   switch: " + " ".join(f"{r['q']}:{r['nta']}+{r['ntb']}@sm{r['sm']}:gb{r['gb']:.1f}/fl{r['fl']:.1f}/end{r['w0']:.1f}" for r in sw), flush=True)
        v = sorted(r["w0"] / max(1, r["nta"] + r["ntb"]) for r in ns)
        print(f"P25   single-segment us/tile: min {v[0]:.3f} p50 {v[len(v)//2]:.3f} max {v[-1]:.3f}", flush=True)
        print("P25   by sm: " + " ".join(f"{r['sm']}:{r['w0']:.1f}" for r in sorted(rows, key=lambda r: r['sm'])), flush=True)
        del data
        torch.cuda.empty_cache()
try:
    _probe25()
except Exception as e:
    print("P25 ERR", repr(e)[:300], flush=True)
