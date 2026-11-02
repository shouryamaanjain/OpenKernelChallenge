# Same kernel, four timing methods: J = judge (fixed once, no sync, paired with SGLang), JN = judge loop without SGLang,
# A = my A/B (interleaved tiny base, sync per replay), AN = A without the per-replay sync.
import sys, json, statistics, torch
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, load_module, graph_fixed_cost
pdir = "/work/muse_attention_decode"
sys.path.insert(0, pdir)
ref = load_module(pdir + "/reference.py", "reference")
cases = json.load(open(pdir + "/cases.json"))["benchmarks"]
sub = Impl(sys.argv[2], "submission", None)
base = Impl(pdir + "/baseline.py", "baseline", None)
idx = [int(v) for v in sys.argv[1].split(",")]
reps = 40
x = torch.zeros(1, device="cuda")
gt = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): x.add_(1)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
with torch.cuda.graph(gt): x.add_(1)
fixed = graph_fixed_cost()
print(f"fixed (judge) {fixed:.2f}")
def ev():
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
for ci in idx:
    case = cases[ci]
    data = gen(ref, case, None, seed=case["seed"])
    go, _ = capture(sub, data)
    gb, _ = capture(base, data)
    # J: judge loop
    E = [[], []]
    for r in range(reps):
        seq = [0, 1] if r % 2 == 0 else [1, 0]
        for i in seq:
            flush_l2(); a, b = ev(); a.record(); (go if i == 0 else gb).replay(); b.record(); E[i].append((a, b))
    torch.cuda.synchronize()
    T = [[a.elapsed_time(b) * 1e3 - fixed for a, b in e] for e in E]
    ratios = [(T[1][k] + T[1][k + 1]) / (T[0][k] + T[0][k + 1]) for k in range(0, reps - 1, 2)]
    J = statistics.median(T[1]) / statistics.median(ratios)
    Jo = statistics.median(T[0])
    # JN: judge loop, ours alone
    E0 = []
    for r in range(reps):
        flush_l2(); a, b = ev(); a.record(); go.replay(); b.record(); E0.append((a, b))
    torch.cuda.synchronize()
    JN = statistics.median([a.elapsed_time(b) * 1e3 - fixed for a, b in E0])
    # JT: tiny graph inside the same no-sync loop (what 'fixed' should be here)
    Et = []
    for r in range(reps):
        flush_l2(); a, b = ev(); a.record(); gt.replay(); b.record(); Et.append((a, b))
    torch.cuda.synchronize()
    JT = statistics.median([a.elapsed_time(b) * 1e3 for a, b in Et])
    # A: interleaved tiny, sync per replay
    to, tb = [], []
    for r in range(reps):
        for k, g in enumerate((go, gt)):
            flush_l2(); a, b = ev(); a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            (to if k == 0 else tb).append(a.elapsed_time(b) * 1e3)
    A = statistics.median(to) - statistics.median(tb)
    # AN: interleaved tiny, no sync
    E2 = [[], []]
    for r in range(reps):
        for k, g in enumerate((go, gt)):
            flush_l2(); a, b = ev(); a.record(); g.replay(); b.record(); E2[k].append((a, b))
    torch.cuda.synchronize()
    AN = statistics.median([a.elapsed_time(b) * 1e3 for a, b in E2[0]]) - statistics.median([a.elapsed_time(b) * 1e3 for a, b in E2[1]])
    print(f"{case['load']:>10s} {case['layer']:8s} J {J:7.2f} (ours-med {Jo:7.2f}, sglang {statistics.median(T[1]):7.2f})  JN {JN:7.2f}  "
          f"A {A:7.2f}  AN {AN:7.2f}  | tiny no-sync {JT:5.2f} vs fixed {fixed:5.2f}, tiny sync {statistics.median(tb):5.2f}", flush=True)
    del go, gb, data
    torch.cuda.empty_cache()
