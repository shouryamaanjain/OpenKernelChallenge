"""Per-launch timeline of one graph replay (cold L2): start offset, duration, name.
usage: python prof_seq.py <impl.py> <bench_index> [--reps N]"""
import argparse, json, os, sys, collections
import torch
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, gpu_lock, load_module  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("impl"); ap.add_argument("index", type=int); ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--test", action="store_true")
args = ap.parse_args()
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
if os.environ.get("MUSE_RS"):
    _g = ref.generate_weights
    ref.generate_weights = lambda seed, device="cuda", router_seed=None: _g(seed, device=device, router_seed=int(os.environ["MUSE_RS"]))
cases = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
_dummy = torch.empty(int(float(os.environ.get("DUMMY_GB", "0")) * (1 << 30)), dtype=torch.uint8, device="cuda") if os.environ.get("DUMMY_GB") else None
impl = Impl(os.path.abspath(args.impl), "impl", weights)
case = (cases["tests"] if args.test else cases["benchmarks"])[args.index]
print("case", case)
data = gen(ref, case, weights, seed=case.get("seed", 1))
lock = gpu_lock(); lock.__enter__()
g, _ = capture(impl, data)
for _ in range(3): g.replay()
torch.cuda.synchronize()
from torch.profiler import ProfilerActivity, profile
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(args.reps):
        if os.environ.get("NOFLUSH"):
            torch.cuda._sleep(200000)
        else:
            flush_l2()
        g.replay()
    torch.cuda.synchronize()
evs = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
evs.sort(key=lambda e: e.time_range.start)
if os.environ.get("DBG"):
    for e in evs[:60]: print(e.time_range.start, e.time_range.end - e.time_range.start, e.name[:80])
# split into replays: flush reduce kernels separate them
reps, cur, seen = [], [], False
for e in evs:
    if ("reduce_kernel" in e.name or "spin" in e.name or "sleep" in e.name) and (e.time_range.end - e.time_range.start) > 40:
        if cur and seen: reps.append(cur)
        cur = []; seen = True
        continue
    cur.append(e)
if cur and seen: reps.append(cur)
import collections as _c
n = _c.Counter(len(r) for r in reps).most_common(1)[0][0]
acc = collections.defaultdict(list)
for r in reps:
    if len(r) != n: continue
    t0 = r[0].time_range.start
    for i, e in enumerate(r):
        acc[i].append((e.time_range.start - t0, e.time_range.end - e.time_range.start, e.time_range.end - t0))
import statistics as st
print(f"{'#':>2} {'start':>8} {'dur':>7} {'end':>8}  name")
for i in range(n):
    s = st.median(a[0] for a in acc[i]); d = st.median(a[1] for a in acc[i]); en = st.median(a[2] for a in acc[i])
    print(f"{i:2d} {s:8.1f} {d:7.1f} {en:8.1f}  {[r for r in reps if len(r) == n][0][i].name[:110]}")
tot = [r[-1].time_range.end - r[0].time_range.start for r in reps if len(r) == n]
print("span median", st.median(tot))
