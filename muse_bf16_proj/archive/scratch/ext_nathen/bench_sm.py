# local H100 comparison: the public entry's small-m route (MIT, NathenFernandes) vs our candidates, same inputs
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('nat', '/work/muse_bf16_proj/scratch/ext_nathen/nathen_sub.py'); nat = importlib.util.module_from_spec(spec); spec.loader.exec_module(nat)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=31):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
tab = {k: v for k, v in nat.SM_TABLE_MT.items() if k[1] in (2, 4) and k[0] in ("pooler", "unpooler", "qkv_gate", "o")}
print("routes", tab, flush=True)
st = nat.prepare_small_m(W, table_m={}, table_mt=tab, name="nat_sm_bench")
print("plans", list(st["plans"].keys()), flush=True)
keep = []
for (layer, mt) in tab:
    m = 16 if mt == 2 else 32
    w = W[layer]; n, K = w.shape
    x = torch.randn((m, K), device='cuda').to(torch.bfloat16)
    o = nat.run_small_m(x, layer, n, st)
    if o is None:
        print(layer, m, "no plan"); continue
    torch.cuda.synchronize()
    refo = x.double() @ w.double().t()
    err = float((o.double() - refo).norm() / refo.norm())
    holder = []
    def f(x=x, layer=layer, n=n):
        holder.append(nat.run_small_m(x, layer, n, st))
        if len(holder) > 4: holder.pop(0)
    ob = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep += [ob, x]
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        ts = tg([graph(f), graph(lambda x=x, w=w, ob=ob: torch.mm(x, w.t(), out=ob)), gfix])
    print(f"NAT {layer} m={m} err={err:.1e} t={ts[0] - ts[2]:.2f} cublas={ts[1] - ts[2]:.2f}", flush=True)
