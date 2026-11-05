"""Compute-bound A-path proxy on the H100: one local expert holds all bs tokens (MPASS: bs/8 passes over the same
28 MB, passes 2+ from L2), replays back to back WITHOUT an L2 flush. usage: python tools/abwarm.py a.py b.py ... [--bs 32]"""
import sys, importlib.util, torch, statistics, fcntl, argparse
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
ap = argparse.ArgumentParser(); ap.add_argument('subs', nargs='+'); ap.add_argument('--bs', type=int, default=32)
ap.add_argument('--reps', type=int, default=40); ap.add_argument('--nexp', type=int, default=1)
a = ap.parse_args()
mods = []
for i, path in enumerate(a.subs):
    spec = importlib.util.spec_from_file_location(f'sub{i}', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    mods.append(m)
bs = a.bs
ids = torch.empty((bs, 8), dtype=torch.int64)
for t in range(bs):
    ids[t, 0] = t % a.nexp
    for j in range(1, 8):
        ids[t, j] = 32 + (t * 7 + j) % 200
g = torch.Generator().manual_seed(1)
x = torch.randn((bs, 4096), generator=g).to(torch.bfloat16)
w = torch.rand((bs, 8), generator=g); w = w / w.sum(-1, keepdim=True)
d = {"hidden_states": x.cuda(), "topk_ids": ids.to(torch.int32).cuda(), "topk_weights": w.float().cuda(),
     "config": {"local_start": 0, "local_count": 32}}
wts = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
states = [m.prepare(wts) for m in mods]
names = [p.split('/')[-1].replace('.py', '') for p in a.subs]
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
graphs = []
for m, st in zip(mods, states):
    for _ in range(3): m.kernel_fn(d, st)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr): m.kernel_fn(d, st)
    graphs.append(gr)
ts = [[] for _ in mods]
for r in range(a.reps):
    order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
    for i in order:
        for _ in range(2): graphs[i].replay()  # warm: the expert's weights stay in L2
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); graphs[i].replay(); e1.record(); torch.cuda.synchronize()
        ts[i].append(e0.elapsed_time(e1) * 1e3)
print(f"bs {bs} nexp {a.nexp} warm L2: " + " | ".join(f"{n} {statistics.median(t):7.2f}" for n, t in zip(names, ts)))
