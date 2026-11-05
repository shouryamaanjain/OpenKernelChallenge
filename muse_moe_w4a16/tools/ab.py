"""Interleaved cold-L2 graph-replay A/B of several submissions on the judge cases (and extra seeds).
usage: python tools/ab.py a.py b.py ... [--cases 0,1,2] [--seeds 3] [--reps 20]"""
import sys, json, importlib.util, torch, statistics, fcntl, argparse
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
ap = argparse.ArgumentParser(); ap.add_argument('subs', nargs='+'); ap.add_argument('--cases', default='0,1,2,3,4,5')
ap.add_argument('--seeds', type=int, default=2); ap.add_argument('--reps', type=int, default=20)
a = ap.parse_args()
mods = []
for i, path in enumerate(a.subs):
    spec = importlib.util.spec_from_file_location(f'sub{i}', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    mods.append(m)
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
states = [m.prepare(w) for m in mods]
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
names = [p.split('/')[-1].replace('.py', '') for p in a.subs]
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
tot = [0.0] * len(mods)
for ci in [int(c) for c in a.cases.split(',')]:
    for sd in range(a.seeds):
        case = dict(cases['benchmarks'][ci]); case['seed'] = case.get('seed', 0) + 1000 * sd
        d = ref.generate_input(**case, device='cuda')
        graphs = []
        for m, st in zip(mods, states):
            out = m.kernel_fn(d, st); torch.cuda.synchronize()
            ok, msg = ref.check_implementation(d, out, w)
            if not ok: print('FAIL', msg)
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s): m.kernel_fn(d, st)
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): m.kernel_fn(d, st)
            graphs.append(g)
        ts = [[] for _ in mods]
        for r in range(a.reps):
            order = range(len(mods)) if r % 2 == 0 else range(len(mods) - 1, -1, -1)
            for j in order:
                flush.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); graphs[j].replay(); e1.record(); torch.cuda.synchronize()
                ts[j].append(e0.elapsed_time(e1) * 1e3)
        med = [statistics.median(t) for t in ts]
        for j in range(len(mods)): tot[j] += med[j]
        print(f"case {ci} seed {sd}: " + " | ".join(f"{n} {v:7.1f}" for n, v in zip(names, med)), flush=True)
print("total: " + " | ".join(f"{n} {v:8.1f}" for n, v in zip(names, tot)))
