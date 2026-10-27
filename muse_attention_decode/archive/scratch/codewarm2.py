# Cold-code cost: per case, time our graph replay after an L2 flush (judge-like) vs after a flush followed by a replay
# of the same kernel on another input (code warm in L2 / instruction caches, data cold).
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
impls = []
for k, path in enumerate(sys.argv[2:]):
    spec = importlib.util.spec_from_file_location(f"impl{k}", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); impls.append((path.split("/")[-1], m))
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda")
gb = graph(lambda: x.add_(1))
for ci in [int(v) for v in sys.argv[1].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    data = ref.generate_input(**case, seed=seed, device="cuda")
    dataB = ref.generate_input(**case, seed=seed + 1, device="cuda")
    gs = [graph(lambda m=m: m.kernel_fn(data)) for _, m in impls]
    gB = [graph(lambda m=m: m.kernel_fn(dataB)) for _, m in impls]
    cold = [[] for _ in impls]; warm = [[] for _ in impls]; tb = []
    for rep in range(40):
        for k in range(len(impls)):
            for mode in (0, 1):
                flush.sum()
                if mode: gB[k].replay()
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); gs[k].replay(); b.record(); torch.cuda.synchronize()
                (warm if mode else cold)[k].append(a.elapsed_time(b) * 1e3)
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); gb.replay(); b.record(); torch.cuda.synchronize()
        tb.append(a.elapsed_time(b) * 1e3)
    base = statistics.median(tb)
    print(f"{cases[ci]['load']:>10s} {cases[ci]['layer']:8s} " + "  ".join(
        f"{n}: cold {statistics.median(c) - base:6.2f} warm {statistics.median(w) - base:6.2f}" for (n, _), c, w in zip(impls, cold, warm)), flush=True)
