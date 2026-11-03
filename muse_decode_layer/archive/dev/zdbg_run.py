"""per-CTA unpooler (wgemmz) entry / PDL-wait / done stamps at T = 1: python zdbg_run.py sub_zdbg.py [layer]"""
import os, sys, importlib.util, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
spec = importlib.util.spec_from_file_location("zd", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
layer = sys.argv[2] if len(sys.argv) > 2 else "sliding"
import fcntl
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = m.prepare(w)
ext = m._load()
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda").fill_(1.0)
rows = []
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
        z = ext.zdbg_read().view(3 + 1, 132)[:3].double()
        ent, wt, dn = z[0], z[1], z[2]
        t0 = wt.min()
        e = ((ent - t0) / 1000).tolist(); e.sort()
        dnr = ((dn - t0) / 1000)
        rows.append((e, float(dnr.max()), float((wt.max() - t0) / 1000)))
import numpy as np
E = np.array([r[0] for r in rows])
q = [0, 10, 25, 50, 75, 90, 100, 110, 120, 125, 131]
print("unpooler CTA entry (us rel. to the first PDL-wait return), sorted CTA rank -> median over replays:")
print("  " + " ".join(f"r{k}:{np.median(E[:, k]):+.2f}" for k in q))
print(f"  last consumer done {np.median([r[1] for r in rows]):.2f} us after the first wait return; wait spread {np.median([r[2] for r in rows]):.2f}")
# blockIdx vs entry order
z = ext.zdbg_read().view(4, 132)[:3].double()
ent = z[0]
order = torch.argsort(ent).tolist()
print("first 12 CTAs to enter:", order[:12])
print("last 12 CTAs to enter:", order[-12:])
import numpy as np
print("spearman(blockIdx, entry rank):", float(np.corrcoef(np.arange(132), np.argsort(np.argsort(ent.numpy())))[0, 1]))
