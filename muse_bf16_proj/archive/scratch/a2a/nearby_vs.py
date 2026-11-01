# ours (kernel_fn) vs SGLang baseline (baseline.kernel_fn) at off-bucket m, graph replays after a flush (H100, local)
import sys, os, statistics, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def load(p, n):
    spec = importlib.util.spec_from_file_location(n, p); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
mod = load(sys.argv[1], 'sub'); base = load('/work/muse_bf16_proj/baseline.py', 'base')
st = mod.prepare(W); bst = base.prepare(W)
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
rows = []
for a in sys.argv[2:]:
    layer, m = a.split(':')[0], int(a.split(':')[1])
    data = ref.generate_input(m, layer, seed=7)
    g1 = graph(lambda data=data: mod.kernel_fn(data, st)); g2 = graph(lambda data=data: base.kernel_fn(data, bst))
    t = [[], [], []]
    for r in range(25):
        for i, g in enumerate((g1, g2, gfix)):
            FL.sum(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record(); t[i].append((e0, e1))
    torch.cuda.synchronize()
    ms = [statistics.median(x.elapsed_time(y) * 1e3 for x, y in tt) for tt in t]
    ours, sg = ms[0] - ms[2], ms[1] - ms[2]
    print(f"NEARBY {layer:9s} m={m:4d} bucket {mod._bucket(m)}: ours {ours:6.2f} sglang {sg:6.2f} ratio {sg / ours:5.2f}  {st['choice'].get((layer, mod._bucket(m)))}", flush=True)
