"""STG2 timing (sub_v127 -DMOE_TRACE -DSTG2): per CTA, when the helper saw the first W2 run's count complete (102),
staged it (103), when the consumers reached their first W2 run (104) and passed the staging wait (105), vs kernel start.
usage: python tools/stg2trace.py sub.py"""
import sys, importlib.util, fcntl, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.EXTRA_FLAGS = ['-DSTG2'] + sys.argv[2:]
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.empty(64 << 20, dtype=torch.float32, device='cuda')
mod = sub._module()
for bs in (1, 8, 16):
    d = ref.generate_input(bs=bs, sharding='ep8', seed=777, device='cuda')
    for rep in range(3):
        flush.fill_(1.0); torch.cuda.synchronize()
        g = mod.get_trace(); g.zero_()
        sub.kernel_fn(d, st); torch.cuda.synchronize()
    tr = mod.get_trace().view(132, 128).cpu().long()
    t0 = int(tr[:, 0][tr[:, 0] > 0].min())
    def col(i):
        v = tr[:, i]; v = v[v > t0]
        return (v - t0).double() / 1000.0
    def q(c):
        return f"n {c.numel():3d} med {c.median().item():6.2f}" if c.numel() else "-"
    okA = int((tr[:, 106] == 1).sum()); badA = int((tr[:, 106] == 2).sum()); okB = int((tr[:, 107] == 1).sum()); badB = int((tr[:, 107] == 2).sum())
    print(f"bs {bs:3d}: staged path used: run A ok {okA} stale {badA} | run B ok {okB} stale {badB}", flush=True)
    print(f"bs {bs:3d}: done1(A) {q(col(102))} | staged {q(col(103))} | consumers reach W2 {q(col(104))} | staged wait done {q(col(105))} | W2data {q(col(3))}", flush=True)
