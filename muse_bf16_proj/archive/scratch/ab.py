"""A/B timing of kernel variants (interleaved, cold L2, graph replays).
usage: python scratch/ab.py layer m 'sub_a.py:ENV=..;ENV2=..' 'sub_b.py:...' [--reps 60]
Each variant: file path, then optional env assignments applied before building (e.g. SKFLAGS=NOESC;U1=2)."""
import argparse, importlib.util, os, statistics, sys, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
ap = argparse.ArgumentParser()
ap.add_argument('layer'); ap.add_argument('m', type=int); ap.add_argument('variants', nargs='+')
ap.add_argument('--reps', type=int, default=60)
ap.add_argument('--base', action='store_true')
args = ap.parse_args()
W = ref.generate_weights(ref.WEIGHTS_SEED)
mods = []
for k, v in enumerate(args.variants):
    path, _, envs = v.partition(':')
    saved = {}
    for kv in [e for e in envs.split(';') if e]:
        key, _, val = kv.partition('=')
        saved[key] = os.environ.get(key); os.environ[key] = val
    spec = importlib.util.spec_from_file_location(f'var{k}', path); mod = importlib.util.module_from_spec(spec)
    sys.modules[f'var{k}'] = mod; spec.loader.exec_module(mod)
    st = mod.prepare(W)
    mods.append((v, mod, st))
    for key, val in saved.items():
        if val is None: os.environ.pop(key, None)
        else: os.environ[key] = val
if args.base:
    spec = importlib.util.spec_from_file_location('base', '/work/muse_bf16_proj/baseline.py'); bm = importlib.util.module_from_spec(spec); spec.loader.exec_module(bm)
    mods.append(('sglang', bm, bm.prepare(W)))
data = ref.generate_input(args.m, args.layer, seed=11)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
graphs = []
for name, mod, st in mods:
    out = mod.kernel_fn(data, st); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(data, out, W)
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): mod.kernel_fn(data, st)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): mod.kernel_fn(data, st)
    graphs.append(g)
    if not ok: print('CHECK FAIL', name, msg)
x0 = torch.zeros(1, device='cuda'); gf = torch.cuda.CUDAGraph()
with torch.cuda.graph(gf): x0.add_(1)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
allg = graphs + [gf]
ev = [[] for _ in allg]
for r in range(args.reps):
    order = list(range(len(allg))) if r % 2 == 0 else list(reversed(range(len(allg))))
    for i in order:
        FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); allg[i].replay(); b.record(); ev[i].append((a, b))
torch.cuda.synchronize()
ts = [sorted(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
fixed = statistics.median(ts[-1])
for (name, _, _), t in zip(mods, ts[:-1]):
    print(f"{args.layer} m={args.m} {name:60s} med {statistics.median(t) - fixed:6.2f}  p20 {t[len(t)//5] - fixed:6.2f}  p80 {t[4*len(t)//5] - fixed:6.2f}")
