# L2-resident proxy on custom shapes: l2proxy_shape.py "B,ctx,layer,qlen,spread;..." pool impl.py ...
import sys, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
impls = []
for k, path in enumerate(sys.argv[3:]):
    spec = importlib.util.spec_from_file_location(f"impl{k}", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); impls.append((path.split("/")[-1], m))
pool = int(sys.argv[2])
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda"); gb = graph(lambda: x.add_(1))
for shp in sys.argv[1].split(";"):
    b, ctx, layer, ql, spread = shp.split(",")
    data = ref.generate_input(batch=int(b), ctx=int(ctx), heads="tp8", layer=layer, seed=7, q_len=int(ql), spread=spread, dist="coherent", page=1, device="cuda")
    pt = data["page_table"]; data["page_table"] = torch.where(pt >= 0, pt % pool, pt)
    gs = [graph(lambda m=m: m.kernel_fn(data)) for _, m in impls]
    ts = [[] for _ in impls]; tb = []
    for rep in range(30):
        for k, g in enumerate(gs + [gb]):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); bb = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); bb.record(); torch.cuda.synchronize()
            (ts[k] if k < len(gs) else tb).append(a.elapsed_time(bb) * 1e3)
    base = statistics.median(tb)
    print(f"{shp:28s} pool {pool}: " + "  ".join(f"{n}: {statistics.median(t) - base:7.2f}" for (n, _), t in zip(impls, ts)), flush=True)
