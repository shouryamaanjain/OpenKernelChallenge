# H100 timelines of router m=256 / 128 variants without prepare (random hi / lo pack; timing only): where does rtzy lose
# ~0.5 us before "issued" vs rtz? Compares ZCTA (641) / no ZCTA (1152) / TL (4737) rtzy with rtz (129).
import importlib.util, sys, torch, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
spec = importlib.util.spec_from_file_location('m', 'scratch/runs34/exp56.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
ext = M._get_ext()

_FLB = None
def _tl_stats(fn, buf, G, W, slots, reps=31):
    global _FLB
    if _FLB is None:
        _FLB = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    rows = []
    for r in range(reps):
        buf.zero_(); _FLB.sum(); fn(); torch.cuda.synchronize()
        v = buf.view(G, W)[:, :].double()
        t0 = v[:, 0][v[:, 0] > 0].min()
        rows.append([((v[:, k] - t0) / 1e3) for k in slots])
    out = []
    for i, k in enumerate(slots):
        med = sorted(float(rr[i][rr[i] > -1e6].median()) for rr in rows)[reps // 2]
        mx = sorted(float(rr[i][rr[i] > -1e6].max()) for rr in rows)[reps // 2]
        out.append((med, mx))
    return out
dev = 'cuda'
pkz = (torch.randn(256 * 8192 * 2, device=dev) * 0.01).to(torch.bfloat16)
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    for m, chs in ((256, [('rtzy', 2, 8, 7, 2, 3, 1, 0, 641),
                          ('rtzy', 2, 8, 7, 2, 3, 1, 0, 4737), ('rtzy', 2, 8, 7, 2, 3, 1, 0, 37505), ('rtzy', 2, 8, 7, 2, 3, 1, 0, 21121), ('rtzy', 2, 8, 7, 2, 3, 1, 0, 53889)]),
                   (128, [('rtz', 1, 8, 8, 1, 3, 1, 0, 129), ('rtzy', 1, 8, 8, 1, 3, 1, 0, 4737), ('rtzy', 1, 8, 8, 1, 3, 1, 0, 37505), ('rtzy', 1, 8, 8, 1, 3, 1, 0, 53889)])):
        for ch in chs:
            RW, KBC, OPT = ch[1], ch[2], ch[8]
            G = ((m + 127) // 128) * (8 // RW) * (128 // KBC) + (4 if (ch[0] == "rtzy" and OPT & 512) else 0)
            x = torch.randn(m, 8192, device=dev).to(torch.bfloat16)
            out = torch.empty(m, 256, device=dev, dtype=torch.float32)
            tl = torch.zeros(G * 16, dtype=torch.int64, device=dev)
            tk = torch.zeros(4096, dtype=torch.int32, device=dev); rd = torch.zeros(1024, dtype=torch.int32, device=dev)
            f_ = ext.rtzy_run if ch[0] == "rtzy" else ext.rtz_run
            fn = lambda: f_(pkz, x, out, tk, rd, tl, ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], ch[8])
            try:
                fn(); torch.cuda.synchronize()
                res = _tl_stats(fn, tl, G, 16, [0, 1, 2, 8 + 3, 8 + 7, 3, 6, 4, 5])
                names = ["start", "issued", "kb0", "kb3", "kb7", "loopend", "epoch", "rdy", "end"]
                print(f"m={m} {ch}: " + " ".join(f"{n} {a:.2f}/{b:.2f}" for n, (a, b) in zip(names, res)), flush=True)
            except Exception as e:
                print(f"m={m} {ch} failed: {str(e)[:150]}", flush=True)
