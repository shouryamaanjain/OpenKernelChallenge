"""o-proj per-CTA stamps (dev/build_odbg2.py build): python odbg2_run.py sub_odbg2.py [layer]  (env BB, QL)"""
import os, sys, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch, numpy as np
import reference as ref
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
spec = importlib.util.spec_from_file_location("od", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
layer = sys.argv[2] if len(sys.argv) > 2 else "sliding"
import fcntl
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = m.prepare(w)
ext = m._load()
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda").fill_(1.0)
R = []
for seed in (11, 12, 13):
    d = ref.generate_input(batch=int(os.environ.get("BB", "1")), ctx=80000, layer=layer, seed=seed, q_len=int(os.environ.get("QL", "1")), spread="fixed", dist="soft", page=1)
    out = m.kernel_fn(d, st); torch.cuda.synchronize()
    pairs = torch.bincount((out[2].long() // 32).flatten(), minlength=8)
    d["local_start"].fill_(32 * int(pairs.argmax().item()))
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): m.kernel_fn(d, st)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    gn = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gn):
        m.kernel_fn(d, st)
    for r in range(12):
        flush.sum(); torch.cuda.synchronize()
        gn.replay(); torch.cuda.synchronize()
        if r < 2: continue
        z = ext.odbg_read().view(30, 132).double()
        n = int((z[0] > 0).sum()); z = z[:, :n]
        t0 = z[1].min()
        R.append(((z - t0) / 1000).numpy())
A = np.stack(R)   # reps x 5 x n
names = ["entry", "post-wait", "1st stage", "cons done", "drain done"] + [f"stage {i}" for i in range(10)] + ["dw loop end", "dw wait ret"] + [f"arrive {i}" for i in range(10)]
print(f"o-proj B={os.environ.get('BB', '1')} L={os.environ.get('QL', '1')} {layer}: n CTAs {A.shape[2]}; us rel. to the first post-wait return (median over {A.shape[0]} replays)")
for i, nm in enumerate(names):
    v = A[:, i, :]
    if not (v > -1e5).all() or np.isnan(v).any(): v = np.where(v < -1e5, np.nan, v)
    print(f"  {nm:11s}: min {np.nanmedian(np.nanmin(v, 1)):+6.2f}  p10 {np.nanmedian(np.nanpercentile(v, 10, axis=1)):+6.2f}  med {np.nanmedian(np.nanmedian(v, 1)):+6.2f}  p90 {np.nanmedian(np.nanpercentile(v, 90, axis=1)):+6.2f}  max {np.nanmedian(np.nanmax(v, 1)):+6.2f}")
