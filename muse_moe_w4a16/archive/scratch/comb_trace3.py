import sys, torch
sys.path.insert(0, "/work/muse_moe_w4a16")
exec(open("/work/muse_moe_w4a16/scratch/ncols_probe.py").read().split("sub = load(")[0])
ref = load("/work/muse_moe_w4a16/reference.py", "reference")
sub = load("/work/muse_moe_w4a16/scratch/sub_v178tr2.py", "subtr2")
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = sub.prepare(w)
d = diag(1, [1, 1])
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for r in range(3):
    flush.sum(); torch.cuda.synchronize()
    sub._own_kernel_fn(d, st["own"]); torch.cuda.synchronize()
    tr = sub._module(1).get_trace().view(132, 128).cpu()
    t1 = tr[:, 1][tr[:, 1] > 0].min().item()
    print([(s, round((tr[0, s].item() - t1) / 1000, 2) if tr[0, s].item() > 10**15 else tr[0, s].item()) for s in (1, 111, 112, 126, 127, 80, 81, 82)])
