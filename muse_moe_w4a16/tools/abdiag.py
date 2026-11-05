"""Interleaved cold-L2 graph-replay A/B of several submissions on W-only diag routings (all 32 experts with the same
token count). usage: python tools/abdiag.py a.py b.py ... [--counts 16,32,48] [--reps 15]"""
import sys, importlib.util, torch, statistics, fcntl, argparse
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
ap = argparse.ArgumentParser(); ap.add_argument('subs', nargs='+'); ap.add_argument('--counts', default='16,32,48')
ap.add_argument('--reps', type=int, default=15)
a = ap.parse_args()
mods = []
for i, path in enumerate(a.subs):
    spec = importlib.util.spec_from_file_location(f'sub{i}', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    mods.append(m)
def diag(cnt):
    bs = cnt * 4
    ids = torch.full((bs, 8), -1, dtype=torch.int64); fill = [0] * bs; start = 0
    for e in range(32):
        for i in range(cnt):
            t = (start + i) % bs; ids[t, fill[t]] = e; fill[t] += 1
        start += cnt
    g = torch.Generator().manual_seed(1)
    x = torch.randn((bs, 4096), generator=g).to(torch.bfloat16)
    w = torch.rand((bs, 8), generator=g); w = w / w.sum(-1, keepdim=True)
    return {"hidden_states": x.cuda(), "topk_ids": ids.to(torch.int32).cuda(), "topk_weights": w.float().cuda(),
            "config": {"local_start": 0, "local_count": 32}}
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
states = [m.prepare(w) for m in mods]
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
names = [p.split('/')[-1].replace('.py', '') for p in a.subs]
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
tot = [0.0] * len(mods)
for cnt in [int(c) for c in a.counts.split(',')]:
    d = diag(cnt)
    graphs = []
    for m, st in zip(mods, states):
        for _ in range(2): m.kernel_fn(d, st)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): m.kernel_fn(d, st)
        graphs.append(g)
    ts = [[] for _ in mods]
    for r in range(a.reps):
        for i, g in enumerate(graphs if r % 2 == 0 else graphs[::-1]):
            j = i if r % 2 == 0 else len(graphs) - 1 - i
            flush.mul_(1.0)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts[j].append(e0.elapsed_time(e1) * 1e3)
    med = [statistics.median(t) for t in ts]
    for i in range(len(mods)): tot[i] += med[i]
    print(f"W{cnt}a: " + " | ".join(f"{n} {v:7.1f}" for n, v in zip(names, med)), flush=True)
print("total: " + " | ".join(f"{n} {v:7.1f}" for n, v in zip(names, tot)))
