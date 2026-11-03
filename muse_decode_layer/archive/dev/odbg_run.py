"""per-CTA unpooler (wgemmz) entry / PDL-wait / done stamps at T = 1: python zdbg_run.py sub_zdbg.py [layer]"""
import os, sys, importlib.util, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
spec = importlib.util.spec_from_file_location("od", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
layer = sys.argv[2] if len(sys.argv) > 2 else "sliding"
import fcntl
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = m.prepare(w)
ext = m._load()
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda").fill_(1.0)
rows = []
drs = []
for seed in (11, 12, 13):
    d = ref.generate_input(batch=int(os.environ.get("BB", "1")), ctx=80000, layer=layer, seed=seed, q_len=int(os.environ.get("QL", "1")), spread="fixed", dist="soft", page=1)
    out = m.kernel_fn(d, st); torch.cuda.synchronize()
    ids = out[2]
    pairs = torch.bincount((ids.long() // 32).flatten(), minlength=8)
    d["local_start"].fill_(32 * int(pairs.argmax().item()))
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): m.kernel_fn(d, st)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        m.kernel_fn(d, st)
    for r in range(12):
        flush.sum(); torch.cuda.synchronize()
        g.replay(); torch.cuda.synchronize()
        if r < 2: continue
        z4 = ext.odbg_read().view(4, 132).double(); gn = int((z4[0] > 0).sum()); z = z4[:3, :gn]; dr = z4[3, :gn]
        ent, wt, dn = z[0], z[1], z[2]
        t0 = wt.min()
        o = torch.argsort(ent)
        rows.append((((ent[o] - t0) / 1000).tolist(), ((wt[o] - t0) / 1000).tolist(), ((dn[o] - t0) / 1000).tolist())); drs.append(((dr - dn) / 1000).tolist())
import numpy as np
print("o-proj CTA entry / post-wait start / done (us rel. to the first post-wait start), by entry rank (median over replays):")

E = np.array([r[0] for r in rows]); W = np.array([r[1] for r in rows]); D = np.array([r[2] for r in rows])
n = E.shape[1]
for k in sorted(set([0, n // 8, n // 4, n // 2, 3 * n // 4, n - 12, n - 6, n - 3, n - 1])):
    print(f"  rank {k:3d}: entry {np.median(E[:, k]):+6.2f}  wait-ret {np.median(W[:, k]):+6.2f}  done {np.median(D[:, k]):+6.2f}")
print(f"  n {n}; done: min {np.median(D.min(1)):.2f} med {np.median(np.median(D, 1)):.2f} max {np.median(D.max(1)):.2f}; corr(entry rank, done) {np.median([np.corrcoef(np.arange(n), d)[0, 1] for d in D]):+.2f}")

DR = np.array(drs)
print(f"  drain after consumers done: med {np.median(DR):.2f} us, p90 {np.percentile(DR, 90):.2f}, max {DR.max():.2f}")
