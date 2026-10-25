import sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v25.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tgraphs(gs, reps=30):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
x0 = torch.zeros(1, device='cuda')
empty = graph(lambda: x0.add_(1))
CFG = {128: [(128, 136, 4, 4), (128, 144, 4, 4), (128, 144, 4, 6), (128, 136, 2, 4), (128, 80, 4, 5), (128, 136, 1, 6)],
       256: [(256, 136, 2, 3)]}
keep = []
for m in (128, 256):
    for layer in ["qkv_gate", "o", "pooler", "unpooler"]:
        w = W[layer].contiguous()
        x = torch.randn((m, w.shape[1]), device='cuda').to(torch.bfloat16)
        refo = x.double() @ w.double().t()
        gs, names = [empty], ["empty"]
        o1 = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda'); keep.append(o1)
        gs.append(graph(lambda o1=o1, x=x, w=w: torch.mm(x, w.t(), out=o1))); names.append("cublas")
        for c in CFG[m]:
            o = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda'); keep.append(o)
            try:
                ext.dg_run(w, x, o, *c, nodbg); torch.cuda.synchronize()
            except Exception as e:
                print(layer, m, c, "failed", str(e)[:100]); continue
            err = float((o.double() - refo).norm() / refo.norm())
            if err > 5e-3: print(layer, m, c, "bad err", err); continue
            gs.append(graph(lambda o=o, x=x, w=w, c=c: ext.dg_run(w, x, o, *c, nodbg))); names.append(str(c))
        ts = tgraphs(gs)
        print(f"{layer:9s} m={m}: " + " | ".join(f"{n} {t - ts[0]:.2f}" for n, t in zip(names[1:], ts[1:])), flush=True)
