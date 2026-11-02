"""GPU-wide DRAM throughput per time bin for the hybrid's A path (traced a8/a32 builds), judge-like routings.
usage: python scratch/aggbw2.py sub.py bs grid [bin_us] [reps]"""
import sys, importlib.util, torch, fcntl, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
sub.EXTRA_FLAGS = ['-DMOE_IT']
bs = int(sys.argv[2]); grid = int(sys.argv[3]); B = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
reps = int(sys.argv[5]) if len(sys.argv) > 5 else 12
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
def set_grid(s, g):
    if isinstance(s, dict):
        for k in list(s):
            if k == "grid" and isinstance(s[k], int): s[k] = g
            else: set_grid(s[k], g)
if grid: set_grid(st, grid)
G = grid or 132
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
UNIT = 36864
mod = sub._module(bs)
allc = []
for rep in range(reps):
    d = ref.generate_input(bs, 'ep8', seed=99000 + rep, device='cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    flush.sum(); torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); out = sub.kernel_fn(d, st); b.record(); torch.cuda.synchronize()
    ev = a.elapsed_time(b) * 1e3
    tr = mod.get_trace().view(-1, 128).cpu().long()[:G]
    t0 = int(tr[:, 0][tr[:, 0] > 0].min())
    ends = []; tot = 0
    for cta in range(G):
        for k in range(100):
            v = int(tr[cta, 10 + k])
            if v < t0 or v - t0 > 5e6: break
            kind = v & 7
            u = 1 if kind <= 2 else 16
            ends.append((((v & ~7) - t0) / 1000.0, u, kind))
            tot += u
    kend = (tr[:, 7][tr[:, 7] > 0].max().item() - t0) / 1000.0
    nb = int(kend / B) + 2
    bins = [0] * nb
    for t, u, k in ends: bins[min(int(t / B), nb - 1)] += u
    allc.append((ev, kend, tot, bins))
    print(f"rep {rep}: ev {ev:.1f} us, kernel end {kend:.1f}, units {tot} ({tot * UNIT / 1e6:.0f} MB) | " +
          " ".join(f"{m * UNIT / (B * 1e6):.2f}" for m in bins), flush=True)
