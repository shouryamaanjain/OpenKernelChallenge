"""Per-routing time vs routing features (cold-L2 graph replays), to see what the judge-like routings cost beyond bytes.
usage: python tools/routereg.py sub.py --bs 16 --seeds 40 --reps 8"""
import sys, importlib.util, torch, statistics, fcntl, argparse
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
ap = argparse.ArgumentParser(); ap.add_argument('sub'); ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--seeds', type=int, default=40); ap.add_argument('--reps', type=int, default=8)
ap.add_argument('--diag', default='')
a = ap.parse_args()
spec = importlib.util.spec_from_file_location('sub', a.sub); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = m.prepare(w)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
rows = []
for sd in range(a.seeds):
    d = ref.generate_input(bs=a.bs, sharding='ep8', seed=90000 + sd, device='cuda')
    ids = d['topk_ids'].long().flatten(); loc = ids[ids < 32]
    cnt = torch.bincount(loc, minlength=32); nz = cnt[cnt > 0]
    ne, npairs, mx = len(nz), int(nz.sum()), int(nz.max())
    passes = int(((nz + 7) // 8).sum())
    out = m.kernel_fn(d, st); torch.cuda.synchronize()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): m.kernel_fn(d, st)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): m.kernel_fn(d, st)
    ts = []
    for r in range(a.reps):
        flush.sum()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    t = statistics.median(ts)
    rows.append((ne, passes, npairs, mx, t))
    print(f"seed {sd:3d}: experts {ne:2d} passes {passes:2d} pairs {npairs:3d} max {mx:3d} | {t:7.1f} us | per pass {t / passes:5.2f}", flush=True)
# least squares t = a + b * passes
n = len(rows); xs = [r[1] for r in rows]; ys = [r[4] for r in rows]
mx_, my_ = sum(xs) / n, sum(ys) / n
b = sum((x - mx_) * (y - my_) for x, y in zip(xs, ys)) / max(1e-9, sum((x - mx_) ** 2 for x in xs)); a0 = my_ - b * mx_
print(f"fit: t = {a0:.1f} + {b:.2f} * passes  (H100 DRAM-only would be {28.3e6 / 3.15e6:.2f} per pass)")
