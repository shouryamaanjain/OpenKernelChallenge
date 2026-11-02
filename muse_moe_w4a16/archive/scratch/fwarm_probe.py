"""per-CTA final-pass duration (DBG(4) barrier passed -> DBG(5) end) for FWARM-warmed vs not-warmed CTAs (dbg build)"""
import sys, importlib.util, torch, fcntl, os, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
G = int(os.environ.get("GRID", "0") or 0)
defs = tuple(sub._X__main_defines(("-DOKC_PRMTSC=1",))) + ("-DOKC_PRMTSC=1", "-DOKC_DEBUG=1")
ext = sub._X__ext(defs)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for bs, seed in ((32, 41001), (128, 20221), (256, 20059)):
    d = ref.generate_input(bs, 'ep8', seed=seed, device='cuda')
    res = {1: [], 2: []}
    for rep in range(8):
        flush.add_(1.0)
        out, dbg = sub._X__run_dbg(ext, d, st, G) if hasattr(sub, "_X__run_dbg") else (None, None)
        if dbg is None:
            print("no dbg runner in this file"); sys.exit(0)
        torch.cuda.synchronize()
        g = G or 132
        t = dbg[:g * 8].view(g, 8).cpu().double()
        t2 = dbg[g * 8:g * 8 + g * 32].view(g, 32).cpu()
        for c in range(g):
            fl = int(t2[c, 11])
            if fl in (1, 2) and t[c, 4] > 0 and t[c, 5] > t[c, 4]:
                res[fl].append((t[c, 5] - t[c, 4]).item() / 1000.0)
    for fl, name in ((2, "warmed"), (1, "cold")):
        v = res[fl]
        if v: print(f"bs{bs}: {name:6s} n={len(v):4d} final dur med {statistics.median(v):.2f} p90 {sorted(v)[int(len(v)*0.9)]:.2f} max {max(v):.2f} us", flush=True)
