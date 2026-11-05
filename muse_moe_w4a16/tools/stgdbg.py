import sys, importlib.util, torch, re, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_moe_w4a16/sub_v143.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
sub.EXTRA_FLAGS = ['-DTRACE_SMEM', '-DSTG2', '-DNBST_N=2', '-DDBG_STG']
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for bs, seed in ((8, 20053), (1, 20001)):
    d = ref.generate_input(bs=bs, sharding='ep8', seed=seed, device='cuda')
    for _ in range(3): sub.kernel_fn(d, st)
    torch.cuda.synchronize(); flush.sum(); torch.cuda.synchronize()
    sub.kernel_fn(d, st); torch.cuda.synchronize()
    tr = sub._module(bs).get_trace().view(132, 128).cpu().long()
    su, ok, bw, rd = tr[:, 100], tr[:, 101], tr[:, 102], tr[:, 103]
    print(f"bs {bs}: CTAs using the staged path {int((su > 0).sum())}/132, staged uses {int(su.sum())}, ok {int(ok.sum())}, "
          f"barrier wait ns median {bw[su > 0].double().median().item() if (su > 0).any() else -1:.0f}, staged read ns {rd[su > 0].double().median().item() if (su > 0).any() else -1:.0f}")
