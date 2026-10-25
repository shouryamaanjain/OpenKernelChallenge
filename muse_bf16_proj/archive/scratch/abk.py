# kernel-level A/B between two submission builds: same candidate configs, interleaved cold-L2 graph timing
import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
A = load(os.environ['SA'], 'a'); B = load(os.environ['SB'], 'b')
W = ref.generate_weights(ref.WEIGHTS_SEED)
cfgs = []
for item in os.environ['CFGS'].split(';'):
    layer, m, ch = item.split(':'); ch = eval(ch); cfgs.append((layer, int(m), ch))
for mod in (A, B):
    mod.CANDS = {}
    for layer, m, ch in cfgs:
        mod.CANDS.setdefault((layer, mod._bucket(m)), []).append(ch)
sa, sb = A.prepare(W), B.prepare(W)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=40):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
keep = []
for layer, m, ch in cfgs:
    data = ref.generate_input(m, layer, seed=77 + m)
    x = data["x"]; n = data["config"]["n"]
    odt = torch.float32 if layer == "router" else torch.bfloat16
    oa = torch.empty((m, n), dtype=odt, device='cuda'); ob = torch.empty_like(oa); keep += [oa, ob]
    A._run(sa, layer, ch, x, oa); B._run(sb, layer, ch, x, ob); torch.cuda.synchronize()
    oka, _ = ref.check_implementation(data, oa, W); okb, msgb = ref.check_implementation(data, ob, W)
    ga = graph(lambda: A._run(sa, layer, ch, x, oa)); gb = graph(lambda: B._run(sb, layer, ch, x, ob))
    ts = tg([ga, gb])
    print(f"{layer:9s} m={m:3d} {str(ch):26s} A {ts[0]:6.2f}  B {ts[1]:6.2f}  diff {ts[1]-ts[0]:+.2f}  (ok {oka} {okb})", flush=True)
