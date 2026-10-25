"""dev/probe2.py = sub_v37 with the moe kernel's MOE_TRACE build + an H200 probe in prepare(): standalone moe_forward on
synthetic routings with the judge-like per-expert token counts (T = 1, 8, 16, 32, 128, 256); prints phase timestamps
(min/med/max over CTAs, us after the earliest CTA start) and cold-L2 graph timings."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v37.py", "/home/ubuntu/okc-work/muse_decode_layer/dev/probe2.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


for a in ("", "_attn", "_moe"):
    s = s.replace(f'"muse_layer_v37{a}"', f'"muse_layer_p2{a}"')
sub1('''  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lstart = __ldg(p.ls_ptr);
''', '''  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lstart = __ldg(p.ls_ptr);
  if (tid == 0) TRACE(8);
''')
sub1('extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"], verbose=False)\n    return _moe',
     'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-DMOE_TRACE"], verbose=False)\n    return _moe')
sub1('functions=["moe_forward"],', 'functions=["moe_forward", "get_trace"],')
i = s.index('MOE_CPP = """')
j = s.rindex('"""', 0, i)
s = s[:j] + '''
torch::Tensor get_trace() {
  auto t = torch::empty({132 * 128}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_trace, sizeof(unsigned long long) * 132 * 128, 0, cudaMemcpyDeviceToDevice);
  return t;
}
''' + s[j:]
s = s.replace('MOE_CPP = """', 'MOE_CPP = """\ntorch::Tensor get_trace();', 1)
PROBE_PY = r'''

_PROBE_COUNTS = {1: [1, 1], 8: [4, 3, 3, 2, 1, 1], 16: [11, 5, 4, 4, 2, 2, 1], 32: [23, 7, 5, 4, 4, 3, 2, 1, 1, 1],
                 128: [56, 20, 16, 15, 14, 13, 10, 9, 6, 5, 5, 3, 3, 3, 2, 1],
                 256: [104, 39, 35, 34, 26, 22, 19, 18, 11, 9, 7, 5, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1]}


def _probe2(st):
    import statistics
    dev = "cuda"
    mod = _moe_mod()
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    ls = torch.zeros(1, dtype=torch.int32, device=dev)
    out = []
    for T, counts in _PROBE_COUNTS.items():
        ids = torch.full((T, 8), 0, dtype=torch.int32)
        for t in range(T):
            loc = [e for e, c in enumerate(counts) if c > t][:8]
            row = loc + [40 + k for k in range(8 - len(loc))]
            ids[t] = torch.tensor(row, dtype=torch.int32)
        ids = ids.to(dev)
        wts = torch.full((T, 8), 0.125, dtype=torch.float32, device=dev)
        pn = (torch.randn(T, 4096, device=dev) * 0.5).to(torch.bfloat16)
        moe = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
        def run():
            mod.moe_forward(pn, ids, wts, ls, st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                            st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 1)
        run(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): run()
        ts = []
        for _ in range(30):
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
        flush.sum(); g.replay(); torch.cuda.synchronize()
        tr = mod.get_trace().cpu().view(132, 128).double()
        t0 = tr[:, 0].min()
        r = (tr - t0) / 1000.0
        names = [(8, "wait"), (1, "sched"), (110, "tma1"), (2, "stage1"), (3, "w2"), (5, "cdone"), (127, "cbar"), (6, "comb"), (7, "end")]
        parts = []
        for k, n in names:
            ok = tr[:, k] > 0
            if ok.sum() == 0: continue
            c = r[ok.nonzero().view(-1), k]
            parts.append(f"{n} {c.min():.1f}/{c.median():.1f}/{c.max():.1f}")
        out.append(f"MOE T={T} e={len(counts)} graph {statistics.median(ts):.1f}us | " + " ".join(parts))
    print("\n".join(out), flush=True)
'''
sub1("\n\ndef _unpermute_quads(xp, out):", PROBE_PY + "\n\ndef _unpermute_quads(xp, out):")
sub1("    torch.cuda.synchronize()\n    return st\n", "    torch.cuda.synchronize()\n    _probe2(st)\n    return st\n")
open(OUT, "w").write(s)
print("wrote", OUT)
