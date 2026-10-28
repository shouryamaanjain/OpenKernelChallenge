# Sensitivity of the real kernel to the cache-row layout: original scattered page table vs per-request sorted vs contiguous.
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
impls = []
for k, arg in enumerate(sys.argv[2:]):
    path, _, sets = arg.partition(":")
    spec = importlib.util.spec_from_file_location(f"impl{k}", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for kv in filter(None, sets.split("|")):
        kk, vv = kv.split("=", 1); setattr(m, kk, eval(vv))
    impls.append((arg.split("/")[-1], m))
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
    base_data = ref.generate_input(**case, seed=seed, device="cuda")
    pt = base_data["page_table"]
    B, MP = pt.shape
    layouts = {"scattered": pt.clone()}
    srt = pt.clone()
    for b in range(B):
        row = srt[b]; v = row[row >= 0]; row[: v.numel()] = v.sort().values
    layouts["sorted-per-req"] = srt
    cont = torch.where(pt >= 0, torch.arange(B, device="cuda")[:, None] * MP + torch.arange(MP, device="cuda")[None, :], pt).to(torch.int32)
    layouts["contiguous"] = cont
    for lname, ptab in layouts.items():
        data = dict(base_data); data["page_table"] = ptab
        gs = [graph(lambda m=m, d=data: m.kernel_fn(d)) for _, m in impls]
        ts = [[] for _ in impls]; tb = []
        for rep in range(30):
            for k, g in enumerate(gs + [gb]):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b_ = torch.cuda.Event(enable_timing=True)
                a.record(); g.replay(); b_.record(); torch.cuda.synchronize()
                (ts[k] if k < len(gs) else tb).append(a.elapsed_time(b_) * 1e3)
        base = statistics.median(tb)
        print(f"{cases[ci]['load']:>10s} {lname:16s} " + "  ".join(f"{n}: {statistics.median(t) - base:7.2f}" for (n, _), t in zip(impls, ts)), flush=True)
print("DONE")
