"""dev/probe5.py = sub_v101 + an H200 MoE probe at import: the moe kernel alone (random NVFP4 weights, synthetic routings
with the scored shapes' local per-expert token counts), cold-L2 graph replays, swept over the W-unit schedule cost
scale (runtime knob), plus per-CTA trace summaries (MOE_TRACE build). Prints PROBE lines into the run log."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v101.py", "/home/ubuntu/okc-work/muse_decode_layer/dev/probe5.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


s = s.replace("muse_layer_v101", "muse_layer_p5")
# runtime W-cost scale (x10)
sub1("""__device__ __forceinline__ int wcost(int nv) {  // schedule cost of a W unit (16 m-tiles x full K) by token variant
  return nv <= 16 ? WC16 : nv <= 32 ? WC32 : nv <= 48 ? WC48 : WC64;""",
     """__device__ int g_wcs10 = 10;
__device__ __forceinline__ int wcost(int nv) {  // schedule cost of a W unit (16 m-tiles x full K) by token variant
  return (nv <= 16 ? WC16 : nv <= 32 ? WC32 : nv <= 48 ? WC48 : WC64) * g_wcs10 / 10;""")
# trace build + host helpers
old2 = 'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"], verbose=False)\n    return _moe'
sub1(old2, 'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-DMOE_TRACE"], verbose=False)\n    return _moe')
sub1('functions=["moe_forward"],', 'functions=["moe_forward", "get_trace", "moe_set_wcs"],')
i = s.index('MOE_CPP = """')
j = s.rindex('"""', 0, i)
s = s[:j] + '''
torch::Tensor get_trace() {
  auto t = torch::empty({132 * 128}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_trace, sizeof(unsigned long long) * 132 * 128, 0, cudaMemcpyDeviceToDevice);
  return t;
}
void moe_set_wcs(int64_t v) { int x = (int)v; cudaMemcpyToSymbol(g_wcs10, &x, sizeof(int)); }
''' + s[j:]
sub1('MOE_CPP = """', 'MOE_CPP = """\ntorch::Tensor get_trace();\nvoid moe_set_wcs(int64_t v);')

PROBE = r'''

def _moe_probe5():
    import statistics, time
    t_start = time.time()
    dev = "cuda"
    mod = _moe_mod()
    g = torch.Generator(device=dev).manual_seed(5)
    E = 32
    mw1 = torch.randint(0, 256, (E, 512, 32, 1152), dtype=torch.uint8, device=dev, generator=g)
    mw2 = torch.randint(0, 256, (E, 256, 32, 1152), dtype=torch.uint8, device=dev, generator=g)
    mw1[..., 1024:] = 0x30
    mw2[..., 1024:] = 0x30
    gs = torch.ones(E, device=dev)
    postw = torch.ones(4096, device=dev)
    inter = torch.full((SIB_MAX_M * 8 + 1, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
    zbuf = torch.full((SIB_MAX_M * 8 + 1, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
    ctrl = torch.zeros((128,), dtype=torch.int32, device=dev)
    mss = torch.zeros((SIB_MAX_M * 8,), dtype=torch.float32, device=dev)
    xp = torch.zeros(((SIB_MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=dev)
    ip = torch.zeros_like(xp)
    ls = torch.zeros((1,), dtype=torch.int32, device=dev)
    grid = torch.cuda.get_device_properties(dev).multi_processor_count
    flush = torch.ones(48 << 20, dtype=torch.float32, device=dev)   # 192 MB > L2
    scen = [("d1", 1, [1, 1]), ("v1", 8, [3, 3, 3, 2, 1, 1]), ("d16", 16, [11, 5, 4, 4, 2, 2, 1]),
            ("d32", 32, [23, 7, 5, 4, 4, 3, 2, 1, 1, 1]),
            ("v16", 128, [57, 22, 17, 15, 14, 13, 11, 10, 6, 5, 4, 3, 3, 2, 1, 1]),
            ("v32", 256, [103, 39, 36, 32, 26, 23, 19, 19, 10, 10, 7, 6, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1])]
    import random
    rnd = random.Random(7)
    for name, T, counts in scen:
        ids = [[None] * 8 for _ in range(T)]
        fill = [0] * T
        locs = rnd.sample(range(E), len(counts))
        for e, c in zip(locs, counts):
            toks = sorted(range(T), key=lambda t: (fill[t], rnd.random()))[:c]
            for t in toks:
                ids[t][fill[t]] = e
                fill[t] += 1
        for t in range(T):
            nl = rnd.sample(range(E, 256), 8 - fill[t])
            for k in range(fill[t], 8):
                ids[t][k] = nl[k - fill[t]]
        idt = torch.tensor(ids, dtype=torch.int32, device=dev)
        wts = torch.full((T, 8), 0.125, device=dev)
        x = (torch.randn((T, 4096), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        out = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
        logits = torch.zeros((T, 256), device=dev)
        rbias = torch.zeros(256, device=dev)
        call = lambda: mod.moe_forward(x, idt, wts, ls, mw1, mw2, gs, gs, postw, inter, zbuf, out, ctrl, xp, ip, grid, 0,
                                       logits, rbias, 0, mss)
        for _ in range(2): call()
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            call()
        res = []
        for wcs in (10, 15, 20, 30):
            mod.moe_set_wcs(wcs)
            ts = []
            for r in range(12):
                flush.sum()
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); gr.replay(); e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) * 1000.0)
            ts = ts[2:]
            # per-CTA trace of the last replay
            t = mod.get_trace().cpu().view(132, 128).double()
            t0 = t[:, 0].min()
            cd = (t[:, 5] - t0) / 1000.0
            en = (t[:, 7] - t0) / 1000.0
            fs = (t[:, 2] - t0) / 1000.0
            w1u = (t[:, 3] - t0) / 1000.0
            nw = (t[:, 122] + t[:, 123])
            wm = nw > 0
            wtxt = f"W-CTAs {int(wm.sum())} cd med {cd[wm].median():.1f} max {cd[wm].max():.1f}; " if wm.any() else ""
            res.append(f"wcs{wcs}: {statistics.median(ts):.1f}us (min {min(ts):.1f}) | first {fs.median():.1f} W2 {w1u.median():.1f} "
                       f"cd med {cd.median():.1f} max {cd.max():.1f} end {en.max():.1f} | {wtxt}A-CTAs cd med {cd[~wm].median():.1f}")
        mod.moe_set_wcs(10)
        print(f"PROBE {name} T={T} pairs={sum(counts)}: " + " || ".join(res), flush=True)
    print(f"PROBE done in {time.time() - t_start:.0f}s", flush=True)


try:
    _moe_probe5()
except Exception as _e:
    import traceback
    print("PROBE failed:", repr(_e), traceback.format_exc()[-1500:], flush=True)
'''
s = s.rstrip("\n") + "\n" + PROBE
open(OUT, "w").write(s)
print("wrote", OUT)
