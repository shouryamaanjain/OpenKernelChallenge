# Read the v602p V1F tail stamps: judge-like (flush, graph replay), N replays; per stage durations (clock64, us at SM clock)
#   python stamps.py PROBE.py [N]
import sys, os, json, statistics, importlib.util
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_attention_decode")
import torch
from run import capture, gen, load_module
pdir = "/work/muse_attention_decode"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 60
if hasattr(m, "V1F_DBG"): m.V1F_DBG = int(os.environ.get("DBG", "0"))
case = {k: v for k, v in cases[7].items() if k not in ("load", "weight", "repeats")}
data = gen(ref, case, None, seed=case.get("seed", 1))
m.kernel_fn(data); torch.cuda.synchronize()
g, _ = capture(m.kernel_fn, data)
key = [k for k in m._bufs if isinstance(k, tuple) and len(k) > 5 and k[1] == 8 and k[4] == 15][0]
gpart = m._bufs[key][0]
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
clk = float(os.environ.get("CLK", "1.83"))   # GHz
names = ["loopend(max WG)", "3way merge", "merge->push start", "push issue", "rx wait", "cluster merge+reds", "->ticket bar", "ticket", "finalize"]
rows = {n: [] for n in names}
crit = {n: [] for n in names}
spread = []
for r in range(N):
    flush.sum()
    g.replay(); torch.cuda.synchronize()
    st = gpart[16384:16384 + 2 * 16 * 120].view(torch.int64).view(120, 16).cpu().tolist()
    gt0 = min(x[0] for x in st)
    per = []
    for x in st:
        if x[1] == 0: continue
        le = max(x[2], x[3], x[4])
        d = [le - x[1], x[5] - le, x[6] - x[5], x[7] - x[6], x[8] - x[7], x[9] - x[8], x[10] - x[9], x[11] - x[10], (x[12] - x[11]) if x[15] else 0]
        per.append((x, d))
        for n, v in zip(names, d):
            rows[n].append(v / clk / 1e3)
    # the last arrivers (finalizers): their own chain
    for x, d in per:
        if x[15]:
            for n, v in zip(names, d):
                crit[n].append(v / clk / 1e3)
    spread.append((max(x[13] for x, _ in per) - gt0) / 1e3)
print(f"DBG={os.environ.get('DBG', '0')}: {len(rows[names[0]])} CTA samples; ticket globaltimer end p50 {statistics.median(spread):.2f} us after the first CTA start")
print(f"{'stage':22s} {'all p50':>8s} {'all p90':>8s} | {'finalizers p50':>14s}")
for n in names:
    v = sorted(rows[n]); c = sorted(crit[n])
    print(f"{n:22s} {statistics.median(v):8.3f} {v[int(0.9 * len(v))]:8.3f} | {statistics.median(c) if c else 0:14.3f}")
