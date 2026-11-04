# Knob-column timing on one scored case (judge data + checks): python3 t1f.py SUB CASE REPS "name:K=V|K=V" ...  ("dup:" = defaults)
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ci, reps = int(sys.argv[2]), int(sys.argv[3])
cols = []
for a in sys.argv[4:]:
    name, _, kv = a.partition(":")
    sets = [(k, eval(v)) for k, v in (x.split("=", 1) for x in filter(None, kv.split("|")))]
    cols.append((name, sets))
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight", "repeats")}
seed = case.pop("seed")
seeds = [seed, seed + 11, seed + 22] if case.get("spread") == "agentic" else [seed]
datas = [ref.generate_input(**case, seed=s, device="cuda") for s in seeds]
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def with_sets(sets, fn):
    old = [(k, getattr(m, k)) for k, _ in sets]
    for k, v in sets: setattr(m, k, v)
    try: return fn()
    finally:
        for k, v in old: setattr(m, k, v)
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
gs = []
for name, sets in cols:
    row = []
    for d in datas:
        out = with_sets(sets, lambda: m.kernel_fn(d)); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(d, ref.collect(d, out))
        if not ok: print("CHECK FAIL", name, msg[:200], flush=True)
        row.append(with_sets(sets, lambda d=d: graph(lambda: m.kernel_fn(d))))
    gs.append(row)
x = torch.zeros(1, device="cuda"); gb = graph(lambda: x.add_(1))
ts = [[] for _ in cols]; tb = []
for rep in range(reps):
    order = list(range(len(cols))) if rep % 2 == 0 else list(reversed(range(len(cols))))
    si = (rep // 2) % len(datas)
    for k in order + [-1]:
        g = gs[k][si] if k >= 0 else gb
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        (ts[k] if k >= 0 else tb).append(a.elapsed_time(b) * 1e3)
base = statistics.median(tb)
print(f"case {ci} {cases[ci]['load']} {cases[ci]['layer']} reps {reps}", flush=True)
for (name, sets), t in zip(cols, ts):
    q = sorted(t); n = len(q)
    print(f"  {name:28s} med {statistics.median(t) - base:7.2f}  p25 {q[n // 4] - base:7.2f}  p75 {q[3 * n // 4] - base:7.2f}", flush=True)
