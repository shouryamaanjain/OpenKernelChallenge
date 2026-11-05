"""A/B on one case and one seed offset, more reps. usage: python tools/ab1.py case seed reps a.py b.py ..."""
import sys, subprocess
case, seed, reps = sys.argv[1:4]
subs = sys.argv[4:]
import json, importlib.util, torch, statistics, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
mods = []
for i, path in enumerate(subs):
    spec = importlib.util.spec_from_file_location(f'sub{i}', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); mods.append(m)
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
states = [m.prepare(w) for m in mods]
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
c = dict(cases['benchmarks'][int(case)]); c['seed'] = c.get('seed', 0) + 1000 * int(seed)
d = ref.generate_input(**c, device='cuda')
ids = d['topk_ids'] - d['config']['local_start']; ids = ids[(ids >= 0) & (ids < 32)]
cnt = torch.bincount(ids.flatten().long(), minlength=32); print('expert counts', sorted(cnt[cnt > 0].tolist(), reverse=True))
graphs = []
for m, st in zip(mods, states):
    m.kernel_fn(d, st); torch.cuda.synchronize()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): m.kernel_fn(d, st)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): m.kernel_fn(d, st)
    graphs.append(g)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
ts = [[] for _ in mods]
for r in range(int(reps)):
    for j in (range(len(mods)) if r % 2 == 0 else range(len(mods) - 1, -1, -1)):
        flush.sum(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); graphs[j].replay(); e1.record(); torch.cuda.synchronize(); ts[j].append(e0.elapsed_time(e1) * 1e3)
for p, t in zip(subs, ts):
    t = sorted(t); print(f"{p:14s} median {statistics.median(t):7.1f}  p10 {t[len(t)//10]:7.1f}  p90 {t[9*len(t)//10]:7.1f}")
