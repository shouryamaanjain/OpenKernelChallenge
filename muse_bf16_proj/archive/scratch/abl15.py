import os, sys, importlib.util, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
os.environ["SK_ABL"] = "1"
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v15.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.SK15R["qkv_gate"] = 3; sub.SK15R["pooler"] = 3
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = sub.prepare(W)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(gs, reps=30):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
for layer in ("qkv_gate",):
    for m in (1, 8):
        data = ref.generate_input(m, layer, seed=5)
        gs, names = [], []
        for ab in (0, 1, 16, 2, 18, 3):
            sub.SK15ABL = ab
            gs.append(graph(lambda: sub.kernel_fn(data, st))); names.append(f"abl{ab}")
        ts = tm(gs + [gfix])
        print(f"{layer} m={m}: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)
