"""usage: python scratch/t.py sub_vN.py [--check] [--time] [--ms 1,8,16,32] [--layers a,b] [--reps N]"""
import argparse, importlib.util, statistics, sys, time, fcntl, math
import torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref

ap = argparse.ArgumentParser()
ap.add_argument('sub')
ap.add_argument('--check', action='store_true')
ap.add_argument('--time', action='store_true')
ap.add_argument('--base', action='store_true', help='also time baseline')
ap.add_argument('--ms', default='1,8,16,32,128,256')
ap.add_argument('--layers', default='qkv_gate,o,pooler,unpooler,router')
ap.add_argument('--reps', type=int, default=40)
ap.add_argument('--dist', default='normal')
args = ap.parse_args()

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod); return mod

W = ref.generate_weights(ref.WEIGHTS_SEED)
sub = load(args.sub, 'sub')
t0 = time.time(); st = sub.prepare(W); torch.cuda.synchronize(); print(f'prepare {time.time()-t0:.1f}s')
base = load('/work/muse_bf16_proj/baseline.py', 'base') if args.base else None
bst = base.prepare(W) if base else None
ms = [int(v) for v in args.ms.split(',')]
layers = args.layers.split(',')

FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn, data):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn(data)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): out = fn(data)
    torch.cuda.synchronize()
    return g, out

def time_graphs(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        order = range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))
        for i in order:
            FL.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

if args.check:
    bad = 0
    for layer in layers:
        for m in ms:
            data = ref.generate_input(m, layer, seed=1000 + m, dist=args.dist)
            out = sub.kernel_fn(data, st); torch.cuda.synchronize()
            ok, msg = ref.check_implementation(data, out, W)
            # also check graph replay output with fresh values
            g, gout = graph(lambda d: sub.kernel_fn(d, st), data)
            g.replay(); torch.cuda.synchronize()
            ok2, msg2 = ref.check_implementation(data, gout, W)
            g.replay(); g.replay(); torch.cuda.synchronize()
            ok3, msg3 = ref.check_implementation(data, gout, W)
            if not (ok and ok2 and ok3): bad += 1
            print(f"{'OK ' if ok and ok2 and ok3 else 'BAD'} {layer:9s} m={m:4d}: {msg} | graph {msg2 if not ok2 else 'ok'} | replay3 {msg3 if not ok3 else 'ok'}")
    print('CHECK', 'PASS' if bad == 0 else f'FAIL {bad}')

if args.time:
    lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
    x0 = torch.zeros(1, device='cuda')
    gfix = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gfix): x0.add_(1)
    fixed = time_graphs([gfix], 200)[0]
    print(f'fixed {fixed:.2f}')
    for m in ms:
        line = []
        for layer in layers:
            data = ref.generate_input(m, layer, seed=7)
            gs = [graph(lambda d: sub.kernel_fn(d, st), data)[0]]
            if base: gs.append(graph(lambda d: base.kernel_fn(d, bst), data)[0])
            ts = [t - fixed for t in time_graphs(gs, args.reps)]
            line.append(f"{layer}: {ts[0]:6.2f}" + (f" (sgl {ts[1]:6.2f} {ts[1]/ts[0]:.2f}x)" if base else ''))
        print(f"m={m:4d} | " + ' | '.join(line))
