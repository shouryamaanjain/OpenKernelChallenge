"""per-CTA unpooler (wgemmz) entry / PDL-wait / done stamps at T = 1: python zdbg_run.py sub_zdbg.py [layer]"""
import os, sys, importlib.util, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
spec = importlib.util.spec_from_file_location("pd", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
layer = sys.argv[2] if len(sys.argv) > 2 else "sliding"
import fcntl
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = m.prepare(w)
ext = m._load()
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda").fill_(1.0)
rows = []
smrows = []
for seed in (11, 12, 13):
    d = ref.generate_input(batch=1, ctx=80000, layer=layer, seed=seed, q_len=1, spread="fixed", dist="soft", page=1)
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
        z = ext.pdbg_read().view(4, 132).double()
        ent, wt, dn, smid = z[0], z[1], z[2], z[3]
        smrows.append((smid.tolist(), ((dn - wt.min()) / 1000).tolist()))
        t0 = wt.min()
        o = torch.argsort(ent)
        rows.append((((ent[o] - t0) / 1000).tolist(), ((wt[o] - t0) / 1000).tolist(), ((dn[o] - t0) / 1000).tolist()))
import numpy as np
print("pooler CTA entry / post-wait start / done (us rel. to the first post-wait start), by entry rank (median over replays):")

E = np.array([r[0] for r in rows]); W = np.array([r[1] for r in rows]); D = np.array([r[2] for r in rows])
for k in (0, 16, 32, 64, 96, 116, 124, 131):
    print(f"  rank {k:3d}: entry {np.median(E[:, k]):+6.2f}  wait-ret {np.median(W[:, k]):+6.2f}  done {np.median(D[:, k]):+6.2f}")
print(f"  done: min {np.median(D.min(1)):.2f} med {np.median(np.median(D, 1)):.2f} max {np.median(D.max(1)):.2f}; corr(entry rank, done) {np.median([np.corrcoef(np.arange(132), d)[0, 1] for d in D]):+.2f}")

import collections
dsm = collections.defaultdict(list)
for sm_, d_ in smrows:
    for a, b in zip(sm_, d_):
        dsm[int(a)].append(b)
med = {k: float(np.median(v)) for k, v in dsm.items()}
order = sorted(med, key=lambda k: med[k])
print("fastest SMs (median done):", [(k, round(med[k], 2)) for k in order[:12]])
print("slowest SMs (median done):", [(k, round(med[k], 2)) for k in order[-12:]])
fast = set(list(range(32, 44)) + list(range(78, 88)) + [126, 127])
print("H100 'fast' SM class median done: %.2f vs others %.2f" % (np.median([med[k] for k in med if k in fast]), np.median([med[k] for k in med if k not in fast])))
# per-replay consistency: correlation of per-SM done across replay halves
