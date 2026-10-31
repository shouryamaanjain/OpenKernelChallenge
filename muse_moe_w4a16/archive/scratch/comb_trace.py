import importlib.util, os, sys, statistics, torch
sys.path.insert(0, "/work/muse_moe_w4a16")
exec(open("/work/muse_moe_w4a16/scratch/ncols_probe.py").read().split("sub = load(")[0])
ref = load("/work/muse_moe_w4a16/reference.py", "reference")
sub = load("/work/muse_moe_w4a16/scratch/sub_v178tr.py", "subtr")
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = sub.prepare(w)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for name, d in (("d1x2", diag(1, [1, 1])), ("J8-like 8x", diag(8, [2, 1, 1, 2, 1, 1, 2, 1, 1]))):
    rows = []
    for r in range(6):
        flush.sum(); torch.cuda.synchronize()
        o = sub.kernel_fn(d, st["own"] if "own" in st else st) if False else sub._own_kernel_fn(d, st["own"])
        torch.cuda.synchronize()
        tr = sub._module(d["hidden_states"].shape[0]).get_trace().view(132, 128).cpu()
        t0 = tr[:, 1][tr[:, 1] > 0].min().item()
        rel = lambda c, s: (tr[c, s].item() - t0) / 1000.0 if tr[c, s].item() > 0 else float("nan")
        rows.append([rel(0, 126), rel(0, 127), rel(0, 120), rel(0, 121), rel(0, 122)])
    med = [statistics.median(x[i] for x in rows) for i in range(5)]
    print(f"{name}: CTA0 c126 {med[0]:.2f} c127 {med[1]:.2f} after-bar {med[2]:.2f} after-sum {med[3]:.2f} end {med[4]:.2f} us (vs TRACE(1))", flush=True)
