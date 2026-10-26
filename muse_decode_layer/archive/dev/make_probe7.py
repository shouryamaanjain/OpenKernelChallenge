"""dev/probe3.py = sub_v41 + an H200 probe in prepare(): full-layer kernel timelines (start/dur/end per kernel, us after
the replay's first kernel) on synthetic inputs for decode1 / verify1 / decode16 / decode32 sliding (cold L2)."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v104.py", "/home/ubuntu/okc-work/muse_decode_layer/dev/probe7.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


for a in ("", "_attn", "_moe"):
    s = s.replace(f"\"muse_layer_v104{a}\"", f"\"muse_layer_p7{a}\"")
PROBE = r'''

def _probe3(st):
    import statistics, collections
    from torch.profiler import profile, ProfilerActivity
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(1234)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    mean = torch.randn(8192, generator=gen, device=dev)
    mean = mean / mean.norm() * 8192 ** 0.5
    out = []
    for name, B, L, window in (("d1", 1, 1, 2048), ("v1", 1, 8, 2048), ("d16", 16, 1, 2048), ("d32", 32, 1, 2048),
                               ("v16", 16, 8, 2048), ("v32", 32, 8, 2048)):
        T, ctx = B * L, 80000
        seq_lens = torch.full((B,), ctx, dtype=torch.int32, device=dev)
        max_pages = ctx + L
        total = B * max_pages
        page_table = torch.randperm(total, generator=gen, device=dev).to(torch.int32).view(B, max_pages)
        positions = (seq_lens[:, None].long() + torch.arange(L, device=dev)).reshape(-1)
        cache_loc = torch.gather(page_table.long(), 1, positions.view(B, L)).reshape(-1)
        kc = torch.randn((total, 1, 2, 64), generator=gen, device=dev).to(torch.float8_e4m3fn)
        vc = torch.randn((total, 1, 2, 64), generator=gen, device=dev).to(torch.float8_e4m3fn)
        stream = 0.7 * mean + 0.7 * torch.randn((T, 8192), generator=gen, device=dev)
        attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        data = {"stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
                "cache_seqlens": (seq_lens + L).to(torch.int32), "cu_seqlens_q": torch.arange(0, T + 1, L, dtype=torch.int32, device=dev),
                "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
                "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev),
                "page_table": page_table, "seq_lens": seq_lens, "local_start": torch.tensor([0], dtype=torch.int32, device=dev),
                "config": {"batch": B, "q_len": L, "tokens": T, "hidden": 8192, "num_q_heads": 16, "num_kv_heads": 2,
                           "head_dim": 64, "page_size": 1, "window": window, "rope_theta": 500000.0,
                           "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0, "n_experts": 256,
                           "top_k": 8, "local_experts": 32}}
        for _ in range(2): kernel_fn(data, st)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            kernel_fn(data, st)
        for _ in range(3): g.replay()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(8):
                flush.sum(); g.replay()
            torch.cuda.synchronize()
        evs = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        evs.sort(key=lambda e: e.time_range.start)
        reps, cur, seen = [], [], False
        for e in evs:
            if ("reduce_kernel" in e.name and "splitK" not in e.name) and (e.time_range.end - e.time_range.start) > 40:
                if cur and seen: reps.append(cur)
                cur = []; seen = True
                continue
            cur.append(e)
        if cur and seen: reps.append(cur)
        n = collections.Counter(len(r) for r in reps).most_common(1)[0][0]
        rr = [r for r in reps if len(r) == n]
        lines = []
        for i in range(n):
            st0 = statistics.median(r[i].time_range.start - r[0].time_range.start for r in rr)
            du = statistics.median(r[i].time_range.end - r[i].time_range.start for r in rr)
            en = statistics.median(r[i].time_range.end - r[0].time_range.start for r in rr)
            nm = rr[0][i].name.replace("void ", "").replace("(anonymous namespace)::", "")[:16]
            lines.append(f"{nm}:{st0:.1f}/{du:.1f}/{en:.1f}")
        span = statistics.median(r[-1].time_range.end - r[0].time_range.start for r in rr)
        out.append(f"TL {name} span {span:.1f} | " + " ".join(lines))
        del kc, vc
        torch.cuda.empty_cache()
    print("\n".join(out), flush=True)
'''
sub1("\n\ndef _unpermute_quads(xp, out):", PROBE + "\n\ndef _unpermute_quads(xp, out):")
sub1("    _lt_tune(st, dev)\n    return st\n", "    _lt_tune(st, dev)\n    _probe3(st)\n    return st\n")
open(OUT, "w").write(s)
print("wrote", OUT)
